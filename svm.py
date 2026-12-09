import json
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")  # Importante: evita errores de pantalla/GUI dentro de Docker
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn import svm
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def evaluar_modelos_svm():
    base_dir = Path(__file__).resolve().parent
    directorio_artifacts = base_dir / "reports"
    directorio_artifacts.mkdir(parents=True, exist_ok=True)
    ruta_csv = base_dir / "data" / "recursos_humanos.csv"

    rec_hum = pd.read_csv(ruta_csv)

    # 1. Gráfica de dispersión inicial
    ax = rec_hum[rec_hum["left"] == 1][:50].plot(
        kind="scatter", x="satisfaction_level", y="average_montly_hours",
        color="DarkBlue", label="Sí, dejó la empresa"
    )
    rec_hum[rec_hum["left"] == 0][:50].plot(
        kind="scatter", x="satisfaction_level", y="average_montly_hours",
        color="Yellow", label="No, dejó la empresa", ax=ax
    )
    plt.savefig(directorio_artifacts / "dispersion_inicial.png", bbox_inches="tight")
    plt.close()

    # 2. Preprocesamiento y separación sin fuga de datos
    rec_hum_encoded = pd.get_dummies(rec_hum, columns=["sales", "salary"], drop_first=True)
    X = rec_hum_encoded.drop(columns=["left"])
    y = rec_hum_encoded["left"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=4, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Entrenamiento y matrices de confusión
    kernels = ["linear", "poly", "rbf", "sigmoid"]
    modelos = {}
    reportes_metricas = {}

    for kernel in kernels:
        clf = svm.SVC(kernel=kernel, random_state=4)
        clf.fit(X_train_scaled, y_train)
        modelos[kernel] = clf
        yhat = clf.predict(X_test_scaled)

        reporte_txt = classification_report(y_test, yhat)
        reportes_metricas[kernel] = reporte_txt
        print(f"\n{'='*40}\nRESULTADOS KERNEL: {kernel.upper()}\n{'='*40}\n{reporte_txt}")

        cm = confusion_matrix(y_test, yhat)
        plt.figure(figsize=(4, 4))
        sns.heatmap(cm, annot=True, linewidths=0.5, linecolor="red", fmt="d")
        plt.title(f"Matriz de Confusión - Kernel {kernel}")
        plt.xlabel("y pronosticada")
        plt.ylabel("y real")
        plt.savefig(directorio_artifacts / f"matriz_confusion_{kernel}.png", bbox_inches="tight")
        plt.close()

    # 4. Pronóstico para el perfil del empleado
    nuevo_empleado = pd.DataFrame([{
        "satisfaction_level": 0.5,
        "last_evaluation": 0.75,
        "number_project": 4,
        "average_montly_hours": 200,
        "time_spend_company": 4,
        "Work_accident": 0,
        "promotion_last_5years": 0,
        "sales": "sales",
        "salary": "medium"
    }])

    nuevo_encoded = pd.get_dummies(nuevo_empleado, columns=["sales", "salary"], drop_first=True)
    nuevo_encoded = nuevo_encoded.reindex(columns=X.columns, fill_value=0)
    nuevo_scaled = scaler.transform(nuevo_encoded)

    prediccion = int(modelos["rbf"].predict(nuevo_scaled)[0])

    # 5. Guardar resultado del perfil y métricas en reports/ para verlo en Build Artifacts
    resumen = {
        "perfil_evaluado": nuevo_empleado.to_dict(orient="records")[0],
        "modelo_utilizado": "SVM (kernel=rbf)",
        "prediccion": prediccion,
        "interpretacion": "1 = Deja la empresa" if prediccion == 1 else "0 = Se queda en la empresa"
    }
    with open(directorio_artifacts / "resultado_prediccion.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=4, ensure_ascii=False)

    return prediccion