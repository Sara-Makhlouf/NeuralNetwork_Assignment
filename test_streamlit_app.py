from streamlit.testing.v1 import AppTest


def test_app_loads():
    app = AppTest.from_file("streamlit_app.py").run(timeout=20)

    assert not app.exception
    assert len(app.title) == 1
    assert app.title[0].value == "Sara's Neural Network Studio"
    assert len(app.tabs) == 4


def test_training_run():
    app = AppTest.from_file("streamlit_app.py").run(timeout=20)
    app.button[1].click().run(timeout=30)

    assert not app.exception
    assert "loss_history" in app.session_state
    assert len(app.session_state["loss_history"]) == 120
