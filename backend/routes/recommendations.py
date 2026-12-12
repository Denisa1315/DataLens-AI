from fastapi import APIRouter

from backend.ai.llm import MissingAPIKeyError
from backend.ai.recommendation_engine import (
    InvalidRecommendationResponseError,
    RecommendationServiceError,
    generate_recommendations_detailed,
)
from backend.schemas.recommendations import (
    AIAvailability,
    RecommendationRequest,
    RecommendationResponse,
)
from backend.services.readiness_scoring import calculate_readiness_score

router = APIRouter(tags=["recommendations"])


@router.post(
    "/dataset/recommendations", response_model=RecommendationResponse
)
async def recommend_for_dataset(
    request: RecommendationRequest,
) -> RecommendationResponse:
    readiness = calculate_readiness_score(request)

    try:
        generated = await generate_recommendations_detailed(request)
        report = generated.report
    except MissingAPIKeyError:
        availability = AIAvailability(
            status="missing_api_key",
            message="Gemini recommendations are unavailable because GOOGLE_API_KEY is not configured.",
        )
        report = None
    except InvalidRecommendationResponseError as error:
        availability = AIAvailability(
            status=error.status,
            message=str(error),
            diagnostics=error.diagnostics,
        )
        report = None
    except RecommendationServiceError as error:
        availability = AIAvailability(
            status=error.status,
            message=str(error),
            diagnostics=error.diagnostics,
        )
        report = None
    else:
        availability = AIAvailability(
            status=generated.status,
            message=generated.message,
            diagnostics=generated.diagnostics,
        )

    return RecommendationResponse(
        readiness=readiness,
        ai_availability=availability,
        recommendations=report,
        unavailable_sections=(
            generated.unavailable_sections if report is not None else []
        ),
    )
