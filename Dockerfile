# Use an official, lightweight Python base image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .

# Install dependencies
# --no-cache-dir keeps the image small
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the inference code and fitted model
COPY main.py wine_quality_pipeline.pkl ./

# Expose port 8080 for Google Cloud Run
EXPOSE 8080

# Command to run the API using uvicorn, dynamically checking for the PORT variable
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
