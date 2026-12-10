import json
from pathlib import Path
import pandas as pd
from svm import evaluar_modelos_svm


def test_datos_entrada():
    """Valida que el CSV exista, tenga registros y contenga la variable objetivo."""
    ruta_csv = Path(__file__).resolve().parent / "data" / "recursos_humanos.csv"
    assert ruta_csv.exists(), "No se encontró el archivo recursos_humanos.csv en data/"

    df = pd.read_csv(ruta_csv)
    assert not df.empty, "El DataFrame de recursos humanos está vacío"
    assert "left" in df.columns, "Falta la columna objetivo 'left' en el dataset"


def test_evaluar_modelos_svm():
    """Valida que la predicción sea un entero binario y que se generen los artifacts."""
    prediccion = evaluar_modelos_svm()

    # 1. Validar tipo y valor de retorno
    assert isinstance(prediccion, int), f"Se esperaba un int, se recibió {type(prediccion)}"
    assert prediccion in (0, 1), f"La predicción debe ser 0 o 1, se recibió {prediccion}"

    # 2. Validar que se hayan guardado las gráficas y el JSON en reports/
    directorio_reports = Path(__file__).resolve().parent / "reports"
    archivos_esperados = [
        "dispersion_inicial.png",
        "matriz_confusion_linear.png",
        "matriz_confusion_poly.png",
        "matriz_confusion_rbf.png",
        "matriz_confusion_sigmoid.png",
        "resultado_prediccion.json",
    ]

    for archivo in archivos_esperados:
        ruta_archivo = directorio_reports / archivo
        assert ruta_archivo.exists(), f"No se generó el artefacto esperado: {archivo}"
        assert ruta_archivo.stat().st_size > 0, f"El archivo generado está vacío: {archivo}"

    # 3. Validar estructura del JSON de predicción
    with open(directorio_reports / "resultado_prediccion.json", encoding="utf-8") as f:
        contenido = json.load(f)
    assert contenido["prediccion"] == prediccion