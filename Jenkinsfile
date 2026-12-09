pipeline {
    agent any

    stages {
        stage('Verificar Docker') {
            steps {
                sh '''
                    set -e
                    echo "Verificando Docker..."
                    docker --version
                    docker info
                '''
            }
        }

        stage('Construir imagen Docker') {
            steps {
                sh '''
                    set -e
                    docker build -t etl-pytest:${BUILD_NUMBER} .
                '''
            }
        }

        stage('Ejecutar pruebas y generar artefactos SVM') {
            steps {
                script {
                    sh 'mkdir -p reports'

                    int resultadoPruebas = sh(
                        script: '''
                            docker run --rm \
                                -v "${WORKSPACE}/reports:/app/reports" \
                                etl-pytest:${BUILD_NUMBER} \
                                python -m pytest -v \
                                --junitxml=/app/reports/junit.xml
                        ''',
                        returnStatus: true
                    )

                    int resultadoModelo = sh(
                        script: '''
                            docker run --rm \
                                -v "${WORKSPACE}/reports:/app/reports" \
                                etl-pytest:${BUILD_NUMBER} \
                                python -c "from svm import evaluar_modelos_svm; evaluar_modelos_svm()"
                        ''',
                        returnStatus: true
                    )

                    if (resultadoPruebas != 0) {
                        error('Las pruebas pytest fallaron. Revisa el reporte JUnit.')
                    }

                    if (resultadoModelo != 0) {
                        error('No se pudieron generar las gráficas ni el pronóstico SVM.')
                    }
                }
            }
        }
    }

    post {
        always {
            junit(
                testResults: 'reports/junit.xml',
                allowEmptyResults: true
            )

            archiveArtifacts(
                artifacts: 'reports/*',
                allowEmptyArchive: true,
                fingerprint: true
            )
        }
    }
}