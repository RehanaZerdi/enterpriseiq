from fastapi import APIRouter
from api.schemas.chat import FeedbackRequest

router = APIRouter()
_feedback_store = {}

@router.post("/submit")
def submit_feedback(request: FeedbackRequest):
    _feedback_store[request.message_id] = request.rating
    return {"status": "received", 
            "message_id": request.message_id}