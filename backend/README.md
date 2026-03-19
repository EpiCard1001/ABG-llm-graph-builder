# Project Overview
Welcome to our project! This project is built using FastAPI framework to create a fast and modern API with Python.

## Prerequisites

- Python 3.12 or higher
- pip (Python package manager)

## Getting Started 

1. Create a virtual environment (recommended):

> python3.12 -m venv venv

> source venv/bin/activate  # On Windows: venv\Scripts\activate

2. Install Dependency :

> pip install -r requirements.txt -c constraints.txt

## Run backend project
Activate the virtual Environment and run the code `python process_coqa_hf.py --num_stories 10  --output_file coqa_graphs.json`

The final outputs can be seen in the output file you mentioned for the number of stories you selected. 

#### Note Please update NEO4J db details and the Google API for personal Usage in the .env file 
`NEO4J_URI` : Neo4j URL

`NEO4J_USERNAME` : Neo4J database username

`NEO4J_PASSWORD` : Neo4j database user password

`GOOGLE_API_KEY`: Google API Key