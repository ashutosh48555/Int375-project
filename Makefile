.PHONY: install train report test api app

install:
	pip install -r requirements-dev.txt && pip install -e .

train:
	python -m defect_risk.train

report:
	python -m defect_risk.report --scenario inspection_triage
	python -m defect_risk.report --scenario pre_production

test:
	pytest -q

api:
	uvicorn api.main:app --reload

app:
	streamlit run app/streamlit_app.py
