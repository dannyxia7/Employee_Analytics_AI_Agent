# Employee Analytics Agent

## Project Overview
This project processes an Employee/HR dataset and builds an AI agent that can answer questions about the data, including salary, performance, and tenure metrics.

---

## 1. Environment Setup
- Ensure **Python 3.10+** is installed.
- Install required packages. A `requirements.txt` file is included for easy installation:
  ```bash
  pip install -r requirements.txt

---

## 2. Data Preprocessing
1. Run the preprocessing script to generate a cleaned CSV:
   - Remove duplicates based on the **Email** column.
   - Split `Department_Region` into `Department` and `Region`.
   - Standardize phone numbers to `(XXX) XXX-XXXX` format; mark invalid as `NULL`.
   - Round salary values to integers.
   - A **Tenure_Years** column was added during preprocessing to make it easier to answer tenure-related questions.
2. Save the cleaned dataset as `Cleaned_Employee_dataset.csv`.

---

## 3. Initializing the AI Agent
  - Instantiate the agent using:
    ```python
    agent = EmployeeAnalyticsAgent(
        csv_path="Cleaned_Employee_dataset.csv",
        project_id="YOUR_PROJECT_ID"
    )
    ```

## 4. Using the Agent
- Query the agent using the `ask()` method. Example questions:
  - `"Which regions offer the highest average salary?"`
  - `"List top performers in each department."`
  - `"Who are the most tenured employees per department?"`
- The agent uses:
  - Precomputed aggregates (salary by region, department, remote status)
  - Top performers per department
  - Most tenured employees per department
  - Dynamic numeric summaries for unmatched questions
  - Sample rows from the dataset for context

---

## 5. Running via API (Optional)
1. Start the FastAPI service:
   ```bash
   uvicorn api:app --reload

## 6. Recreating the Agent
To recreate the AI agent from scratch:

- Ensure the cleaned dataset `Cleaned_Employee_dataset.csv` is available.
- Install all dependencies using the provided `requirements.txt`.
- Import the `EmployeeAnalyticsAgent` class from the agent script.
- Instantiate the agent with the CSV path and your Vertex AI project ID:
  ```python
  agent = EmployeeAnalyticsAgent(
      csv_path="Cleaned_Employee_dataset.csv",
      project_id="YOUR_PROJECT_ID"
  )

## 7. Dataset Considerations
- The agent uses dynamically computed aggregates for unmatched queries.
- This approach is most suitable for **smaller datasets**.
- For larger datasets, on-the-fly computations may become slow, and a different method or pre-aggregation strategy may be needed.