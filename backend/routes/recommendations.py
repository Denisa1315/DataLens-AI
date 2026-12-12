from fastapi import APIRouter

from backend.ai.llm import MissingAPIKeyError
from backend.ai.recommendation_engine import (
    InvalidRecommendationResponseError,
    RecommendationServiceError,
    generate_recommendations,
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
        report = await generate_recommendations(request)
    except MissingAPIKeyError:
        availability = AIAvailability(
            status="missing_api_key",
            message="Gemini recommendations are unavailable because GOOGLE_API_KEY is not configured.",
        )
        report = None
    except InvalidRecommendationResponseError as error:
        availability = AIAvailability(status="invalid_response", message=str(error))
        report = None
    except RecommendationServiceError as error:
        availability = AIAvailability(status="failed", message=str(error))
        report = None
    else:
        availability = AIAvailability(
            status="available",
            message="Structured Gemini recommendations are available.",
        )

    return RecommendationResponse(
        readiness=readiness,
        ai_availability=availability,
        recommendations=report,
    )
