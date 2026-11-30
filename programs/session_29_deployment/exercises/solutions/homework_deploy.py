"""Session 29 homework - solution: paste into api_fastapi.py to collect user feedback."""
SOLUTION = '''
class Feedback(BaseModel):
    request_id: str
    thumbs_up: bool
    comment: str = Field(default="", max_length=500)


@app.post("/feedback")
def feedback(fb: Feedback):
    log.info(json.dumps({"event": "feedback", **fb.model_dump()}))   # join with request logs later
    return {"ok": True}
'''
print(SOLUTION)
