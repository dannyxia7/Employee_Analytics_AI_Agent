from fastapi import FastAPI
from pydantic import BaseModel
from agent import EmployeeAnalyticsAgent

# Initialize app
app = FastAPI(
    title="Employee Analytics AI Agent",
    description="Ask questions about employee salary, performance, tenure, and more",
    version="1.0.0"
)

# Load agent ONCE at startup
agent = EmployeeAnalyticsAgent(
    csv_path="data/Cleaned_Employee_dataset.csv",
    project_id="annular-orb-307003"
)

# Request schema
class QuestionRequest(BaseModel):
    question: str

# Response schema
class AnswerResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=AnswerResponse)
def ask_agent(request: QuestionRequest):
    """
    Ask a natural-language question about the employee dataset.
    """
    answer = agent.ask(request.question)
    return {"answer": answer}