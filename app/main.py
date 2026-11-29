import components as ui
import streamlit as st

classifier_page = st.Page("views/classifier.py", title="Clasificador", url_path="clasificador", default=True)
estimator_page = st.Page("views/estimator.py", title="Estimador", url_path="estimador")
page = st.navigation([classifier_page, estimator_page], position="hidden")

st.set_page_config(
    page_title=f"FixIt Smart | {page.title}",
    page_icon=str(ui.FAVICON_PATH),
    layout="wide",
)
st.html(ui.STYLESHEET_PATH)
ui.render_header(current=page.title, pages={"Clasificador": classifier_page, "Estimador": estimator_page})
page.run()
