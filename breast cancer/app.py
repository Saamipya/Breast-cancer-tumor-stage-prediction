import streamlit as st
import pandas as pd
import pickle




def main():
    st.title("Breast Cancer Prediction")
    st.write("This is a simple web application that predicts whether a patient's  breast cancer tumor is benign or malignant based on the dimensions and characteristics of the tumor. Please enter the required information below and click on the 'Predict' button to see the result.")
    
    # Load the model and scalar
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scalar.pkl', 'rb') as f:
        scalar = pickle.load(f)


    columns = [ 'radius_mean', 'texture_mean', 'perimeter_mean',
       'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
       'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
       'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
       'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se',
       'fractal_dimension_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave_points_worst',
       'symmetry_worst', 'fractal_dimension_worst']
    
    for i in range(len(columns)):
        columns[i] = st.number_input(columns[i])


    # Create a button to make prediction
    if st.button("Predict"):
        input_data = [[columns[i] for i in range(len(columns))]]
        input_data_scaled = scalar.transform(input_data)
        prediction = model.predict(input_data_scaled)
        if prediction[0] == 1:
            st.error("The patient has a malignant tumor.")
        else:
            st.success("The patient has a benign tumor.",color="green")

if __name__ == "__main__":
    main()