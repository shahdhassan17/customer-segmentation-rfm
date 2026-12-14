
pipeline {
    agent any

    options {
        timestamps()
    }

    stages {
        stage('Install Dependencies') {
            steps {
                sh '''
                    docker run --rm \
                      -v "$WORKSPACE:/app" \
                      -w /app \
                      python:3.14-slim \
                      sh -c "pip install --no-cache-dir -r requirements.txt pytest httpx ruff"
                '''
            }
        }

        stage('Code Quality - Ruff') {
            steps {
                sh '''
                    docker run --rm \
                      -v "$WORKSPACE:/app" \
                      -w /app \
                      python:3.14-slim \
                      sh -c "pip install --no-cache-dir ruff && ruff check ."
                '''
            }
        }

        stage('Run Tests') {
            steps {
                sh '''
                    docker run --rm \
                      -v "$WORKSPACE:/app" \
                      -w /app \
                      python:3.14-slim \
                      sh -c "pip install --no-cache-dir -r requirements.txt pytest httpx && python -m pytest -q"
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                sh '''
                    docker build -t customer-segmentation-api:${BUILD_NUMBER} .
                '''
            }
        }
    }
}
