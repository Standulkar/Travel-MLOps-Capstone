
import streamlit as st
import pandas as pd
import joblib
import os

# PROJECT PATHS


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "hotels.csv")



# LOAD MODEL ARTIFACTS


user_hotel_matrix = joblib.load(
    os.path.join(MODEL_DIR, "user_hotel_matrix.pkl")
)

user_hotel_normalized = joblib.load(
    os.path.join(MODEL_DIR, "user_hotel_normalized.pkl")
)

user_similarity_df = joblib.load(
    os.path.join(MODEL_DIR, "user_similarity.pkl")
)



# 3. LOAD HOTEL DATASET


df = pd.read_csv(DATA_PATH)

hotel_summary = df.groupby("name").agg(
    total_bookings=("travelCode", "count"),
    average_price=("price", "mean"),
    average_stay=("days", "mean"),
    location=("place", "first")
).reset_index()



# HOTEL RECOMMENDATION FUNCTION


def recommend_hotels(user_id, top_n=5):

    if user_id not in user_hotel_matrix.index:
        return pd.Series(dtype=float)

    # Find the 5 most similar users
    similar_users = (
        user_similarity_df.loc[user_id]
        .drop(user_id)
        .sort_values(ascending=False)
        .head(5)
    )

    # Calculate weighted recommendation scores
    scores = (
        user_hotel_normalized.loc[similar_users.index]
        .T.dot(similar_users)
        / similar_users.sum()
    )

    # Exclude hotels already booked by the selected user
    scores = scores[
        user_hotel_matrix.loc[user_id] == 0
    ]

    return scores.sort_values(ascending=False).head(top_n)



#  STREAMLIT PAGE CONFIGURATION


st.set_page_config(
    page_title="Hotel Recommendation System",
    page_icon="🏨",
    layout="wide"
)



#  APPLICATION HEADER


st.title("🏨 Hotel Recommendation System")

st.write(
    "Discover personalized hotel recommendations "
    "based on historical booking patterns."
)

st.divider()


#  USER SELECTION


st.subheader("Find Your Hotel Recommendations")

available_users = user_hotel_matrix.index.tolist()

selected_user = st.selectbox(
    "Select User ID",
    available_users
)



# DISPLAY RECOMMENDATIONS


if st.button("Recommend Hotels", type="primary"):

    recommendations = recommend_hotels(
        selected_user,
        top_n=5
    )

    if recommendations.empty:

        st.warning(
            "No new hotel recommendations available for this user."
        )

    else:

        st.success(
            f"Top hotel recommendations for User {selected_user}"
        )

        for hotel, score in recommendations.items():

            details = hotel_summary[
                hotel_summary["name"] == hotel
            ].iloc[0]

            st.subheader(f"🏨 {hotel}")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Average Price",
                    f"{details['average_price']:.2f}"
                )

            with col2:
                st.metric(
                    "Average Stay",
                    f"{details['average_stay']:.2f} days"
                )

            with col3:
                st.metric(
                    "Total Bookings",
                    int(details["total_bookings"])
                )

            st.write(f"📍 **Location:** {details['location']}")

            st.write(
                f"⭐ **Recommendation Score:** {score:.4f}"
            )

            st.divider()



#  HOTEL POPULARITY VISUALIZATION


st.header("Hotel Insights")

st.subheader("Hotel Popularity")

popularity_data = hotel_summary[
    ["name", "total_bookings"]
].set_index("name")

st.bar_chart(popularity_data)


#  AVERAGE HOTEL PRICE VISUALIZATION


st.subheader("Average Hotel Price")

price_data = hotel_summary[
    ["name", "average_price"]
].set_index("name")

st.bar_chart(price_data)


# STAY DURATION VISUALIZATION


st.subheader("Booking Distribution by Stay Duration")

stay_data = df["days"].value_counts().sort_index()

st.bar_chart(stay_data)