import os
import hopsworks
from dotenv import load_dotenv
from feature_pipeline import get_feature_groups

load_dotenv()
project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                          api_key_value=os.getenv("HOPSWORKS_API_KEY"))
raw_fg, feat_fg = get_feature_groups(project.get_feature_store())
df = feat_fg.read()
print(df.shape)
print(df.sort_values("timestamp")[["timestamp", "aqi", "temp_c", "uv_index", "was_imputed"]].tail())