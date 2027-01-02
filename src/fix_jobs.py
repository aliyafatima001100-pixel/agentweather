"""Stop stuck Hopsworks jobs, turn off statistics and restart the stopped save jobs.

python src/fix_jobs.py              full repair, run by hand with the schedules paused
python src/fix_jobs.py --stop-only  only stop jobs stuck for 30+ minutes (hourly workflow)
"""
import os
import re
import sys
import time

import hopsworks
import pandas as pd
from dotenv import load_dotenv

DONE = {"FINISHED", "FAILED", "KILLED", "INITIALIZATION_FAILED", "FRAMEWORK_FAILURE",
        "APP_MASTER_START_FAILED"}
SAVE_JOB = re.compile(r"(.+)_(\d+)_offline_fg_materialization$")
OLD_TABLES = {("weather_features", 4), ("weather_features", 5)}   # no longer used
WAIT_MINUTES = 15


def age_minutes(execution):
    started = pd.to_datetime(execution.submission_time, utc=True)
    return (pd.Timestamp.now(tz="UTC") - started).total_seconds() / 60


def stop_stuck(jobs, older_than):
    """Stop unfinished runs older than the limit; return the names of their jobs."""
    stopped = set()
    for job in jobs:
        for execution in job.get_executions() or []:
            if execution.state not in DONE and age_minutes(execution) >= older_than:
                print(f"[STOP] {job.name}: {execution.state} for {age_minutes(execution):.0f} min")
                execution.stop()
                stopped.add(job.name)
    return stopped


def latest(job):
    return max(job.get_executions() or [], key=lambda e: e.id, default=None)


def run_and_wait(job, pause=20):
    started = job.run(await_termination=False)
    for _ in range(int(WAIT_MINUTES * 60 / pause)):
        time.sleep(pause)
        execution = next(e for e in job.get_executions() if e.id == started.id)
        if execution.state in DONE:
            return execution.state
    execution.stop()
    return "STUCK"


def disable_statistics(fs, jobs):
    for job in jobs:
        match = SAVE_JOB.match(job.name)
        if not match or (match[1], int(match[2])) in OLD_TABLES:
            continue
        try:
            group = fs.get_feature_group(match[1], version=int(match[2]))
            group.statistics_config = False
            group.update_statistics_config()
            print(f"[OK] statistics off for {match[1]}")
        except Exception as e:
            print(f"[WARN] statistics unchanged for {match[1]}: {str(e)[:100]}")


def main():
    load_dotenv()
    project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                              api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    jobs = project.get_job_api().get_jobs()
    if "--stop-only" in sys.argv:
        print(f"{len(stop_stuck(jobs, 30))} stuck jobs stopped")
        return

    stopped = stop_stuck(jobs, 5)
    disable_statistics(project.get_feature_store(), jobs)
    time.sleep(30)     # give stopped runs time to release resources

    todo = []
    for job in jobs:
        match = SAVE_JOB.match(job.name)
        if not match or (match[1], int(match[2])) in OLD_TABLES:
            continue
        last = latest(job)
        if job.name in stopped or (last and last.state == "KILLED"):
            todo.append(job)
    todo.sort(key=lambda j: (not j.name.startswith("agent_state"),
                             not j.name.startswith("raw_observations"), j.name))
    failed = []
    for job in todo:
        print(f"[RUN] {job.name} ...")
        state = run_and_wait(job)
        print(f"      {state}")
        if state == "STUCK":
            raise SystemExit("A job cannot start even on its own: contact Hopsworks support.")
        if state != "FINISHED":
            failed.append(job.name)
    print("[OK] all save jobs finished" if not failed else f"[WARN] check the logs of: {failed}")


if __name__ == "__main__":
    main()
