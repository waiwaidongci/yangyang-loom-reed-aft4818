"""Input contract for 手织机钢筘毛刺复测排程."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-loom-reed-aft'
TITLE = '手织机钢筘毛刺复测排程'
METHOD = '含右删失的 Weibull 加速失效模型'
TEAM = '篱湾手织工房两班钢筘养护组'
WORKFLOW = '织机换筘后班组记录累计使用时长和首次验出毛刺的节点。历史表只算更换件的平均寿命，期末仍完好的钢筘被排除，当前钢筘已安稳运行的时数也未体现在下班复测。'
DOWNSTREAM = '交接考虑现有时数后的近期毛刺概率、条件剩余中位时数，以及按计划织机分派的复测台位。'
RESOURCE = 'loom-reed-wear-intervals'
SAMPLE_FILE = 'liwan-reed-inspection-L12.csv'
MIN_ROWS = 35


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    loom: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    density_teeth_cm: float = Field(ge=4, le=100)
    abrasive_yarn_pct: float = Field(ge=0, le=100)
    beatups_per_minute: float = Field(ge=6, le=160)
    run_hours: float = Field(ge=0.1, le=5000)
    needs_by_hours: float = Field(ge=0, le=120)
    study_record: int = Field(ge=0, le=1)
    burr_found: int = Field(ge=0, le=1)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    forecast_hours: float = Field(50, ge=15, le=120)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows


RULE = {"metric": 'holdout_censored_nll_gain', "operator": '>=', "threshold": 0.12,
        "success_action": 'issue_loom_reed_probe_schedule', "fallback_action": 'verify_loom_reed_lifetime_log'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
