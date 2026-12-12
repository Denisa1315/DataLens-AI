from typing import Annotated, Literal

import pandas as pd
from fastapi import APIRouter, File, Form, UploadFile

from backend.config import MAX_UPLOAD_SIZE_BYTES
from backend.schemas.analysis import AnalysisResponse, InspectResponse
from backend.services.data_analyzer import analyze_dataset
from backend.services.dataset_validator import parse_csv_upload, validate_target
from backend.services.feature_analyzer import analyze_features
from backend.services.feature_typing import infer_feature_types
from backend.services.leakage_detector import detect_potential_leakage
from backend.services.quality_analyzer import analyze_quality
from backend.services.target_analyzer import analyze_target
from backend.utils.helpers import make_json_safe

router = APIRouter(tags=["dataset"])


async def _read_dataset(file: UploadFile) -> pd.DataFrame:
    content = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    return parse_csv_upload(
        filename=file.filename or "",
        content=content,
        max_size_bytes=MAX_UPLOAD_SIZE_BYTES,
    )


@router.post("/dataset/inspect", response_model=InspectResponse)
async def inspect_dataset(
    file: Annotated[UploadFile, File(description="CSV file to inspect")],
) -> dict:
    dataframe = await _read_dataset(file)
    return make_json_safe(analyze_dataset(dataframe, include_preview=True))


@router.post("/dataset/analyze", response_model=AnalysisResponse)
async def analyze_uploaded_dataset(
    file: Annotated[UploadFile, File(description="CSV file to analyze")],
    problem_type: Annotated[Literal["classification", "regression"], Form()],
    target_column: Annotated[str, Form()],
) -> dict:
    dataframe = await _read_dataset(file)
    validate_target(dataframe, target_column, problem_type)

    feature_types = infer_feature_types(dataframe)
    dataset = analyze_dataset(
        dataframe, include_preview=False, feature_types=feature_types
    )
    quality = analyze_quality(dataframe, feature_types)
    target = analyze_target(dataframe, target_column, problem_type)
    features = analyze_features(
        dataframe, target_column, problem_type, feature_types
    )
    leakage = detect_potential_leakage(
        dataframe, target_column, problem_type, quality["identifier_columns"]
    )

    return make_json_safe(
        {
            "dataset": dataset,
            "quality": quality,
            "target_analysis": target,
            "feature_analysis": features,
            "potential_leakage": leakage,
        }
    )
