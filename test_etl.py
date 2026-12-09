from svm import evaluar_modelos_svm

def test_function():
    data=evaluar_modelos_svm()
    assert not data.empty
    assert "left" in data.columns
    