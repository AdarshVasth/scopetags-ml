from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_edit_brief_empty_and_unknown():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and a.dataframe[0].value.shape==(4,4)
    before=a.dataframe[0].value.copy()
    a.text_area[0].set_value('Make the CSS responsive on mobile screens.').run()
    assert not a.exception and not before.equals(a.dataframe[0].value)
    a.text_area[0].set_value('zxqvplmn rtyuio').run()
    assert not a.exception and any('No training vocabulary' in x.value for x in a.warning)
    assert not a.success
    a.text_area[0].set_value('').run()
    assert not a.exception and any('Enter a brief' in x.value for x in a.info)
