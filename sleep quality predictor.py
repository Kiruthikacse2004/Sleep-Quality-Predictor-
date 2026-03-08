import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


data = pd.read_csv("sleep_data.csv")


le_caffeine = LabelEncoder()
le_mood = LabelEncoder()
le_interrupt = LabelEncoder()
le_quality = LabelEncoder()

data["Caffeine"] = le_caffeine.fit_transform(data["Caffeine"])
data["Mood"] = le_mood.fit_transform(data["Mood"])
data["Interruptions"] = le_interrupt.fit_transform(data["Interruptions"])
data["SleepQuality"] = le_quality.fit_transform(data["SleepQuality"])


X = data.drop("SleepQuality", axis=1)
y = data["SleepQuality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred) * 100

print("\n" + "="*45)
print("     SLEEP QUALITY PREDICTOR")
print("="*45)
print(f"Model Accuracy : {accuracy:.2f}%")
print("="*45)


print("\nEnter Your Sleep Details\n")

sleep_duration = float(input("Sleep Duration (hours)           : "))
screen_time = float(input("Screen Time Before Bed (minutes) : "))
exercise = float(input("Exercise Duration (minutes)      : "))
stress = int(input("Stress Level (0-10)               : "))

caffeine = input("Caffeine Intake (None/Low/Moderate/High) : ")
mood = input("Mood (Happy/Neutral/Sad/Anxious)         : ")
interruptions = input("Sleep Interruptions (Yes/No)             : ")


user_data = np.array([[
    sleep_duration,
    screen_time,
    exercise,
    stress,
    le_caffeine.transform([caffeine])[0],
    le_mood.transform([mood])[0],
    le_interrupt.transform([interruptions])[0]
]])

result = model.predict(user_data)[0]
quality = le_quality.inverse_transform([result])[0]

print("\n" + "-"*45)
print("           PREDICTION RESULT")
print("-"*45)
print(f"Predicted Sleep Quality : {quality}")
print("-"*45)

print("\nSuggestions:")

if screen_time > 60:
    print("• Reduce screen time before sleeping")

if stress > 6:
    print("• Try meditation or relaxation techniques")

if exercise < 20:
    print("• Increase physical activity")

if sleep_duration < 6:
    print("• Try to sleep at least 7–8 hours")

if (
    screen_time <= 60 and stress <= 6
    and exercise >= 20 and sleep_duration >= 6
):
    print("• Your habits look good! Keep it up 👍")

print("\n" + "="*45)
print("       Stay Healthy 😴")
print("="*45)
