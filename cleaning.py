# cleaning.py - data cleaning step used by both the notebook and the Streamlit app
def clean_data(X):
    X = X.copy()
    # EDUCATION: 0, 5 and 6 are undocumented codes -> merge into 4 ("others")
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 0 is undocumented -> merge into 3 ("others")
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    return X
