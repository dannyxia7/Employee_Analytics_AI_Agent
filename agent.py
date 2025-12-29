import pandas as pd
import numpy as np
from datetime import datetime
import vertexai
from vertexai.generative_models import GenerativeModel

class EmployeeAnalyticsAgent:
    def __init__(self, csv_path: str, project_id: str, location: str = "us-central1"):
        """
        Initializes the Employee Analytics Agent.
        """
        # Load preprocessed dataset
        self.df = pd.read_csv(csv_path)

        # Precompute useful aggregates as pandas Series for numeric operations
        self.avg_salary_by_region = self.df.groupby("Region")["Salary"].mean().round(2)
        self.avg_salary_by_department = self.df.groupby("Department")["Salary"].mean().round(2)
        self.avg_salary_by_remote = self.df.groupby("Remote_Work")["Salary"].mean().round(2)
        self.performance_distribution = (
            self.df.groupby(["Department", "Performance_Score"]).size().unstack(fill_value=0)
        )

        # Precompute numeric column stats
        numeric_cols = ["Salary", "Age", "Tenure_Years"]
        self.numeric_stats = self.df[numeric_cols].describe().round(2)

        # Initialize Vertex AI
        vertexai.init(project=project_id, location=location)
        self.model = GenerativeModel(model_name="gemini-2.5-flash")

    def _build_prompt(self, user_question: str) -> str:
        """
        Dynamically selects relevant data and builds a prompt for any user question.
        """
        relevant_data = ""
        df = self.df
        q = user_question.lower()

        # Salary by region (handle ties)
        if "salary" in q and "region" in q:
            max_salary = self.avg_salary_by_region.max()
            top_regions = self.avg_salary_by_region[self.avg_salary_by_region == max_salary].to_dict()
            relevant_data += f"Regions with highest average salary:\n{top_regions}\n\n"

        # Salary by department
        if "salary" in q and "department" in q:
            relevant_data += f"Average Salary by Department:\n{self.avg_salary_by_department.to_dict()}\n\n"

        # Salary by remote work
        if "remote" in q and "salary" in q:
            relevant_data += f"Average Salary by Remote_Work:\n{self.avg_salary_by_remote.to_dict()}\n\n"

        # Performance / top performers
        if "performance" in q or "top performer" in q:
            top_performers = (
                df.sort_values(["Department", "Performance_Score"], ascending=[True, False])
                  .groupby("Department")
                  .apply(lambda x: x[["First_Name","Last_Name","Performance_Score"]].to_dict(orient="records"))
                  .to_dict()
            )
            relevant_data += f"Top performers per Department:\n{top_performers}\n\n"

        # Tenure / most tenured
        if "tenure" in q or "tenured" in q:
            top_tenured = (
                df.sort_values(["Department","Tenure_Years"], ascending=[True, False])
                  .groupby("Department")
                  .apply(lambda x: x[["First_Name","Last_Name","Tenure_Years"]].to_dict(orient="records"))
                  .to_dict()
            )
            relevant_data += f"Most tenured employees per Department:\n{top_tenured}\n\n"

        # Numeric column stats
        relevant_data += "Numeric column summary (mean, min, max, std):\n"
        for col in self.numeric_stats.columns:
            stats = self.numeric_stats[col].to_dict()
            relevant_data += f"{col}: {stats}\n"
        relevant_data += "\n"

        # Fallback: last 5 rows of dataset
        sample_rows = df.tail(5)[df.columns]
        relevant_data += f"Sample recent employee records:\n{sample_rows.to_string(index=False)}\n\n"

        # Build the prompt
        prompt = f"""
You are an analytics assistant working with employee data.

DATA CONTEXT
============
{relevant_data}

COLUMN DEFINITIONS
==================
- Salary: annual salary in USD (integer)
- Age: employee age in years
- Tenure_Years: years since joining
- Performance_Score: Poor, Average, Good, Excellent
- Remote_Work: True if employee is remote
- Department and Region: cleaned text columns
- All other columns are self-explanatory

INSTRUCTIONS
============
- Answer questions using ONLY the data above.
- Include multiple top regions/employees if tied.
- Prefer aggregates over individual examples unless asked otherwise.
- Be concise, accurate, and avoid speculation.
- If the data cannot answer a question, say so clearly.

USER QUESTION
=============
{user_question}

ANSWER:
"""
        return prompt

    def ask(self, user_question: str) -> str:
        """
        Sends a dynamically generated prompt to the LLM and returns the answer.
        """
        prompt = self._build_prompt(user_question)
        response = self.model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.2,
                "max_output_tokens": 512
            }
        )
        return response.text