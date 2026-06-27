from typing import Any, List, Optional, Union
from pydantic import BaseModel, Field


class InputItem(BaseModel):
    text: Optional[str] = None
    input_ids: Optional[List[int]] = None
    # per-input override of positions: "all" | "last" | [int,...] | {"char_span":[s,e]}
    positions: Optional[Any] = None


class TokenizeReq(BaseModel):
    texts: List[str]
    add_special_tokens: bool = False


class ExtractReq(BaseModel):
    inputs: List[InputItem]
    add_special_tokens: bool = False
    points: List[str] = ["resid"]
    layers: Any = "all"                       # "all" | [int,...] | {"from","to","step"}
    positions: Any = "all"                    # default positions for items w/o their own
    reduce: List[str] = ["mean"]             # subset of mean|last|max|none
    dtype: str = "float16"                    # storage dtype: float16|float32
    max_tokens: Optional[int] = None
    return_: str = Field("auto", alias="return")   # "file" | "inline" | "auto"
    out_dir: Optional[str] = None            # required if a file is written

    class Config:
        populate_by_name = True
