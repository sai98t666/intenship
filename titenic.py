
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
df = pd.read_csv('Titanic-Dataset.csv')
print("Initial Data:")
print(df.head())
print("\nMissing Values:\n", df.isnull().sum())
df.dropna(subset=['Embarked'], inplace=True)
df['Age'] = df['Age'].fillna(df['Age'].mean())
print("\nAfter Handling Missing Values:\n", df.isnull().sum())
initial_shape = df.shape
df.drop_duplicates(inplace=True)
print(f"\nDuplicates removed: {initial_shape[0] - df.shape[0]}")
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df = pd.get_dummies(df, columns=['Embarked'])
df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True)
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])
print("\nCleaned Data Preview:")
print(df.head())
print("\nData Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
plt.figure(figsize=(15, 10))
num_features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
for i, feature in enumerate(num_features):
    plt.subplot(2, 3, i+1)
    sns.boxplot(y=df[feature])
    plt.title(f'Boxplot of {feature}')
plt.tight_layout()
plt.show()