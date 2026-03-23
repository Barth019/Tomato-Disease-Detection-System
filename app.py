import streamlit as st
import numpy as np
import tensorflow as tf
import cv2 as cv
from PIL import Image

# Load the model
model = tf.keras.models.load_model('toma.h5')

def image_extractor(img):
    # Read the uploaded file using PIL and convert it to an array
    image = Image.open(img)
    image = np.array(image)
    
    # Convert the image to the correct color format and resize
    image = cv.cvtColor(image, cv.COLOR_RGB2BGR)
    image = cv.resize(image, (96, 96))
    image = image / 255.0
    return image.astype(np.float32)

def pred(img):
    image = np.array(image_extractor(img)).reshape(-1, 96, 96, 3)
    pre = ['Bacterial Spot', 'Early Blight', 'Healthy', 'Late Blight', 'Septoria Leaf Spot', 'Yellow Leaf Curl Virus']
    return pre[np.argmax(model.predict(image))]

# Home page function
def Home():
    st.title("Welcome to the Tomato Disease Detection and Treatment App")
    st.write("This web application allows users to detect diseases in tomato plants and provides treatment recommendations.")
    
    st.write("""
        **Features:**
        - Upload images of tomato leaves to detect diseases.
        - Get detailed information about the detected disease.
        - Receive treatment recommendations.
        - Learn how to prevent future infections.
    """)
    
    st.write("Please navigate to the 'Disease Detection' page to start analyzing your tomato plants.")

# Disease Detection Page
def disease_detection_page():
    st.title("Tomato Disease Detection")
    st.write("Upload a picture of your tomato leaf to detect the disease.")
    
    uploaded_file = st.file_uploader("Choose a tomato leaf image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Tomato Leaf Image", use_column_width=True)

            st.write("Classifying the image...")

            # Make a prediction
            result = pred(uploaded_file)
            disease = result

            st.success(f"Disease detected: {disease}")

            # Render the button after prediction
            if st.button("Get Treatment Recommendation"):
                # Recommendations based on the detected disease
                if disease == "Early Blight":
                    st.write(f"### Treatment and Prevention for {disease}")
                    st.write("""
                    **Treatment:**
                    - Fungicides: Use fungicides that contain active ingredients like chlorothalonil, mancozeb, or copper-based compounds to control the spread of early blight. These should be applied at the first sign of disease and repeated as directed.
                    - Pruning and Removing Affected Leaves: Remove the infected leaves and plant parts to reduce the spread of the fungus. Ensure to dispose of these parts away from the garden.
                    - Improve Air Circulation: Thin out plants and ensure proper spacing to allow better air circulation, reducing the humidity around the plants.
                    - Watering Techniques: Water plants at the base rather than overhead to keep foliage dry. Wet foliage encourages the development of fungal spores.
                    - Crop Rotation: If possible, avoid planting the same crop in the same area for consecutive seasons, especially nightshade family plants (e.g., tomatoes, potatoes), to prevent the persistence of the fungus in the soil.
                    
                    **Prevention:**
                    - Use Resistant Varieties: Plant disease-resistant varieties when possible. Many hybrids have been bred to resist early blight.
                    - Maintain Healthy Soil: Keep soil rich in nutrients through composting and using organic matter. Well-nourished plants are less susceptible to disease.
                    - Proper Spacing: Space plants properly to ensure good airflow between them, reducing the humidity levels that favor fungal growth.
                    - Mulching: Use mulch to prevent soil from splashing onto the plant leaves, which can introduce the fungus to the foliage.
                    - Rotate Crops: Practice crop rotation by changing the location of crops each year, especially for tomatoes and potatoes, to reduce the buildup of fungal spores in the soil.
                    - Sanitize Tools and Equipment: Regularly clean garden tools to prevent the spread of the fungus from plant to plant.
                    - Water in the Morning: Water early in the day to allow foliage to dry before nightfall, reducing the chance of fungal growth.
                    """)
                elif disease == "Late Blight":
                    st.write(f"### Treatment and Prevention for {disease}")
                    st.write("""
                    **Treatment**
                    - Fungicide Application: Use fungicides with active ingredients such as chlorothalonil, mancozeb, or copper-based compounds. These fungicides can help control the spread of late blight if applied early. In severe cases, systemic fungicides like those containing mefenoxam or cyazofamid may be more effective.
                    - Remove Infected Plants: Once plants are infected, the disease spreads quickly. Uproot and destroy infected plants (do not compost them) to prevent the spread of the disease to nearby plants. Burn or bag the infected plant material to dispose of it properly.
                    - Improve Air Circulation: Prune plants to allow for better airflow between leaves, reducing humidity levels around the plant, which helps slow the spread of the blight.
                    - Water Carefully: Water plants at the base rather than from above to keep foliage dry. Late blight thrives in moist conditions, so minimizing leaf wetness can help reduce infection.
                    - Use Biological Control Agents: In some cases, beneficial microorganisms such as Trichoderma can be applied to control fungal infections like late blight.

                    **Prevention**
                    - Plant Disease-Resistant Varieties: Use tomato varieties that are resistant or tolerant to late blight. This is one of the most effective ways to prevent the disease.
                    - Ensure Proper Spacing: Space plants adequately to improve air circulation, reducing the humidity around the plants and making the environment less favorable for the spread of late blight.
                    - Mulching: Apply mulch around the base of tomato plants to prevent soil-borne spores from splashing onto the leaves. Mulching also helps regulate soil moisture levels.
                    - Crop Rotation: Practice crop rotation by not planting tomatoes or potatoes in the same location year after year. Rotate with crops not susceptible to late blight.
                    - Avoid Overhead Irrigation: Water plants at the soil level using drip irrigation or soaker hoses to avoid wetting the foliage. Wet leaves encourage the spread of late blight.
                    - Monitor Weather Conditions: Late blight thrives in cool, wet conditions. Monitor the weather, and if conditions are favorable for late blight (high humidity and cool temperatures), consider starting preventative fungicide treatments early.
                    - Sanitize Garden Tools and Equipment: Regularly clean garden tools, equipment, and hands when working with plants to prevent the spread of spores. Disinfect tools after handling any diseased plants.
                    - Use Certified Disease-Free Seeds and Seedlings: Start with healthy, certified disease-free seeds or transplants to minimize the risk of introducing late blight to your garden.
                    """)
                elif disease == "Bacterial Spot":
                    st.write(f"### Treatment and Prevention for {disease}")
                    st.write("""
                    **Treatment**
                    - Copper-Based Fungicides: Copper-based fungicides are commonly used to manage bacterial spot. These fungicides don’t eliminate the bacteria but help control the spread. Apply copper sprays regularly (as per label instructions) starting when the first signs of bacterial spot appear.
                    - Remove Infected Leaves: Remove and dispose of any infected plant parts, including leaves and stems, to reduce bacterial spread. Ensure you do not compost these infected parts, as the bacteria can persist.
                    - Use Antibiotic Sprays: Streptomycin-based products are sometimes used to treat bacterial diseases in tomatoes. These are more effective in seed treatments and early infections.
                    - Prune for Airflow: Prune your tomato plants to improve air circulation. This reduces humidity, which is favorable for bacterial growth.
                    - Use Bactericides: Some bactericides, like those containing streptomycin, can be used during early stages, but their effectiveness may be limited, especially once the infection is established.
                    - Soil Solarization: For severe infections, consider soil solarization by covering the soil with clear plastic to kill bacteria present in the soil.
                    
                    **Prevention**
                    - Use Disease-Resistant Varieties: Planting tomato varieties that are resistant to bacterial spot is the most effective prevention strategy.
                    - Seed Treatment: Use certified, disease-free seeds or treat seeds with hot water (120-125°F for 25 minutes) or a commercial seed treatment to kill bacterial spores.
                    - Avoid Overhead Watering: Watering from above can splash bacteria from the soil onto the leaves. Water at the base of the plant to keep foliage dry.
                    - Practice Crop Rotation: Rotate tomato crops with non-susceptible plants to prevent bacterial build-up in the soil.
                    - Sanitize Garden Tools and Equipment: Clean tools regularly to prevent the spread of bacteria between plants. Using disinfectants like bleach or rubbing alcohol on pruning shears and other tools can help prevent contamination.
                    - Proper Spacing and Pruning: Space plants adequately and prune them to improve airflow and reduce humidity, which can foster bacterial growth.
                    - Avoid Handling Wet Plants: Bacteria are easily spread when plants are wet, so avoid working with them after rain or watering.
                    - Mulching: Apply mulch to the base of plants to reduce soil splashing, which can transfer bacteria to lower leaves.
                    """)
                elif disease == "Septoria Leaf Spot":
                    st.write(f"### Treatment and Prevention for {disease}")
                    st.write("""
                    **Treatment**
                    - Fungicide Application: Use fungicides containing chlorothalonil, copper-based fungicides, or mancozeb. These fungicides can help manage Septoria leaf spot if applied early and consistently, following label instructions.
                    - Remove Infected Leaves: Prune and discard infected leaves as soon as you spot them. This helps reduce the spread of the disease. Do not compost infected plant material; instead, burn or bag it to prevent further contamination.
                    - Improve Air Circulation: Thin out tomato plants to allow better airflow, which reduces humidity and slows down the spread of fungal spores.
                    - Watering Practices: Water plants at the base rather than overhead to avoid wetting the leaves. Wet foliage provides an ideal environment for the fungus to thrive.
                    - Use Mulch: Apply mulch around the base of the plants to prevent soil-borne spores from splashing onto the lower leaves. This helps reduce the chance of infection spreading from the soil to the plant.
                    
                    **Prevention**
                    - Use Disease-Resistant Varieties: Although no tomato variety is completely immune to Septoria leaf spot, some varieties are more tolerant than others. Choosing resistant varieties can help reduce the likelihood of severe infections.
                    - Proper Spacing: Plant tomatoes with adequate spacing to allow for good air circulation between the plants. This reduces the chance of fungal diseases by keeping the foliage dry.
                    - Practice Crop Rotation: Rotate crops yearly by avoiding planting tomatoes or other nightshade plants (like peppers, potatoes, and eggplants) in the same area. This prevents the buildup of Septoria spores in the soil.
                    - Water Early in the Day: Water plants in the morning so that any water on the leaves has time to dry during the day. Avoid watering in the evening when moisture tends to linger, which promotes fungal growth.
                    - Sanitize Garden Tools: Regularly disinfect tools, especially after working with infected plants, to prevent the spread of spores. Use a solution of bleach or rubbing alcohol to sanitize pruning shears, stakes, and other tools.
                    - Remove Debris: Clean up any plant debris, especially at the end of the growing season, to prevent the fungus from overwintering in your garden and reinfecting plants the following season.
                    """)
                elif disease == "Yellow Leaf Curl Virus":
                    st.write(f"### Treatment and Prevention for {disease}")
                    st.write("""
                    **Treatment**
                    - Remove Infected Plants: Unfortunately, there is no cure for Tomato Yellow Leaf Curl Virus (TYLCV). If plants become infected, they should be removed and destroyed immediately to prevent the virus from spreading to other healthy plants. Do not compost infected plants.
                    - Control Whiteflies: Yellow leaf curl virus is primarily spread by whiteflies. To manage the disease, controlling whiteflies is essential. Use insecticidal soaps, horticultural oils, or neem oil to reduce whitefly populations.
                    - Use Reflective Mulch: Reflective mulches, such as silver or aluminum-coated plastic, can deter whiteflies from landing on plants, helping to reduce the spread of TYLCV.
                    - Introduce Beneficial Insects: Natural predators of whiteflies, such as ladybugs and lacewings, can help control whitefly populations and reduce the spread of the virus.
                    
                    **Prevention**
                    - Plant Disease-Resistant Varieties: Some tomato varieties are bred to be resistant to TYLCV. Planting these resistant varieties can significantly reduce the risk of infection.
                    - Control Whitefly Populations Early: Whiteflies are the primary vectors for spreading TYLCV. Monitor your plants early in the season and use insecticidal soaps, neem oil, or horticultural oils to keep whitefly populations under control.
                    - Use Floating Row Covers: Floating row covers can act as a barrier to keep whiteflies from reaching your tomato plants. These covers should be installed early before whiteflies become a problem.
                    - Proper Plant Spacing: Space your tomato plants adequately to promote good air circulation, which helps reduce the likelihood of whitefly infestations.
                    - Practice Crop Rotation: Avoid planting tomatoes in the same spot year after year. Rotating crops helps break the lifecycle of pests, including whiteflies, which can overwinter in the soil.
                    - Sanitize Garden Tools: Clean and disinfect garden tools and equipment regularly, especially after working with infected plants, to prevent the virus from spreading.
                    - Remove Weeds: Weeds can serve as alternate hosts for both the virus and whiteflies. Keep your garden area weed-free to reduce the risk of TYLCV spreading to your tomato plants.
                    - Avoid Planting Near Other Susceptible Plants: Other plants, such as peppers and beans, are also susceptible to TYLCV. Avoid planting them near your tomatoes to prevent cross-infection.
                    """)
                elif disease == "Healthy":
                    st.write("""
                    Your tomato plant appears to be in excellent condition with no signs of disease. Keep up the good work! To maintain the health of your plants, follow these best practices:

                    **Recommendations for Maintaining Healthy Plants:**
                    - Regular Monitoring: Continue to monitor your plants regularly to catch any potential issues early.
                    - Proper Watering: Water your plants consistently at the base to avoid wetting the leaves, which can lead to fungal diseases.
                    - Fertilization: Use balanced fertilizers to provide essential nutrients for sustained growth and productivity.
                    - Mulching: Apply mulch around the base of the plants to conserve moisture, prevent weed growth, and reduce soil-borne diseases.
                    - Good Air Circulation: Prune your plants when necessary and ensure proper spacing between them to improve airflow and prevent disease spread.
                    - Pest Control: Keep an eye out for pests and treat them promptly using organic or chemical pest control methods.
                    - Sunlight: Ensure your plants receive enough sunlight (6-8 hours per day) for optimal growth.
                    """)
                else:
                    st.write("No information available for this disease.")
                
        except Exception as e:
            st.error(f"An error occurred while processing the image: {e}")

# Main function to handle the navigation
def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Disease Detection"])
    
    if page == "Home":
        Home()
    elif page == "Disease Detection":
        disease_detection_page()

if __name__ == "__main__":
    main()
