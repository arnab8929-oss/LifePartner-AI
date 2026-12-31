import pandas as pd

def similarity_score(A,B):
    A = set(A)
    B = set(B)

    intersection = A.intersection(B)
    union = A.union(B)

    result = (len(intersection) / len(union)) * 100
    result = round(result,2)

    return result

def emotional_communication_similarity(boy,girl):
    cols = ['conflict_handling','anger_response','apology_style','sharing_feelings']
    A = []
    B = []

    for col in cols:
        A += list(boy[col])
        B += list(girl[col])

    result = similarity_score(A,B)
    return result

def lifestyle_financial_similarity(boy,girl):
    cols = ['smoking_habit','alcohol_habit','spending_saving_style','sleep_routine']
    A = []
    B = []
    
    for col in cols:
        A += list(boy[col])
        B += list(girl[col])
    
    result = similarity_score(A,B)
    return result

def trust_social_and_family_similarity(boy,girl):
    cols = ['friendship_boundaries','honesty_when_difficult','personal_space_preference','family_involvement']
    A = []
    B = []
    for col in cols:
        A += list(boy[col])
        B += list(girl[col])

    result = similarity_score(A,B)
    return result

def overall_similarity(s1,s2,s3):
    return round((s1 + s2 + s3) / 3,2)
def main():
    boys_df = pd.read_csv("D:\\LifePartnerAI\\datasets\\lifepartner_boy_categorical_answers.csv")
    girls_df = pd.read_csv("D:\\LifePartnerAI\\datasets\\lifepartner_girl_categorical_answers.csv")

    boy1 = boys_df[boys_df["couple_id"] == 1]
    girl1 = girls_df[girls_df["couple_id"] == 3]

    s1 = emotional_communication_similarity(boy1,girl1)
    s2 = lifestyle_financial_similarity(boy1,girl1)
    s3 = trust_social_and_family_similarity(boy1,girl1)

    print(f"Emotional and Communicational Similarity: {s1}")
    print(f"Lifestyle and Financial Similarity: {s2}")
    print(f"Trust Social and Family Similarity:{s3}")
    print(f"Overall Similarity : {overall_similarity(s1,s2,s3)}")
main()
