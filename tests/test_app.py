from streamlit.testing.v1 import AppTest


def test_app_retrieves_without_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    assert not at.exception
    question = [t for t in at.text_input if t.label == "Question"][0]
    question.set_value("When can I remove PMI?").run()
    assert not at.exception
    assert any("PMI" in e.label for e in at.expander)
