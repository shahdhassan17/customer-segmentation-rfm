
pipeline {
    agent any

    options {
        timestamps()
    }

    stages {
        stage('Build CI Image') {
            steps {
                sh '''
                    docker build \
                      -f Dockerfile.ci \
                      -t customer-segmentation-ci:${BUILD_NUMBER} .
                '''
            }
        }

        stage('Code Quality - Ruff') {
            steps {
                sh '''
                    docker run --rm \
                      customer-segmentation-ci:${BUILD_NUMBER} \
                      ruff check .
                '''
            }
        }

        stage('Run Tests') {
            steps {
                sh '''
                    docker run --rm \
                      customer-segmentation-ci:${BUILD_NUMBER} \
                      python -m pytest -q
                '''
            }
        }

        stage('Build Application Image') {
            steps {
                sh '''
                    docker build \
                      -t customer-segmentation-api:${BUILD_NUMBER} .
                '''
            }
        }
    }
}

