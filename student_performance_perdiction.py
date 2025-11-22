import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_excel("Students_Performance_data_set.xlsx")
df['Average attendance on class'] = df['Average attendance on class'].astype(float)

numeric_cols = ['How many hour do you study daily?',
                'Average attendance on class',
                'How many hour do you spent daily on your skill development?',
                'How many hour do you spent daily in social media?',
                'What is your current CGPA?']

df = df.dropna(subset=numeric_cols)
categorical_cols = ['Gender', 'Program', 'Do you have meritorious scholarship ?']
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

features = ['How many hour do you study daily?',
            'Average attendance on class',
            'How many hour do you spent daily on your skill development?',
            'How many hour do you spent daily in social media?',
            'Gender', 'Program', 'Do you have meritorious scholarship ?']

target = 'What is your current CGPA?'

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nModel Evaluation:")
print(f"R² Score: {r2_score(y_test, y_pred):.2f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")


importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
plt.figure(figsize=(10,5))
importances.plot(kind='bar', color='skyblue')
plt.title("Feature Importance")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df[features + [target]].corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()


print("\n--- Predict New Student CGPA ---")
study_hours = float(input("Enter Study Hours per Day: "))
attendance = float(input("Enter Average Attendance %: "))
skill_hours = float(input("Enter Skill Development Hours per Day: "))
social_media = float(input("Enter Social Media Hours per Day: "))
gender_input = input("Enter Gender: ")
program_input = input("Enter Program Name: ")
scholarship_input = input("Do you have meritorious scholarship? (yes/no): ")

def safe_transform(le, value):
    value = value.strip().lower()
    classes_lower = [c.lower() for c in le.classes_]
    if value in classes_lower:
        return le.transform([le.classes_[classes_lower.index(value)]])[0]
    else:
        print(f"⚠️ Warning: '{value}' not found in dataset. Using default value 0.")
        return 0

gender_num = safe_transform(le_dict['Gender'], gender_input)
program_num = safe_transform(le_dict['Program'], program_input)
scholarship_num = safe_transform(le_dict['Do you have meritorious scholarship ?'], scholarship_input)

new_student = pd.DataFrame([[study_hours, attendance, skill_hours, social_media,
                             gender_num, program_num, scholarship_num]],
                           columns=features)

predicted_cgpa = model.predict(new_student)[0]
print(f"\n🎯 Predicted Current CGPA: {predicted_cgpa:.2f}")
