import streamlit as st
import numpy as np
import cv2
import os
# from tabulate import tabulate
import matplotlib.pyplot as plt
from PIL import Image
import io
from image_quality import *
from torn_edge_extract import *
from sklearn.neighbors import NearestNeighbors
import plotly.graph_objects as go

# Custom CSS for button-style navigation
st.markdown("""
<style>
    .nav-button {
        width: 100%;
        padding: 12px 20px;
        margin: 5px 0;
        border: none;
        border-radius: 8px;
        background-color: #f0f2f6;
        color: #262730;
        font-size: 16px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: center;
        display: block;
        text-decoration: none;
    }
    
    .nav-button:hover {
        background-color: #e6e9ef;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    
    .nav-button.active {
        background-color: #1f77b4;
        color: white;
        box-shadow: 0 4px 12px rgba(31,119,180,0.3);
    }
    
    .nav-button.active:hover {
        background-color: #1a6ba8;
    }
    
    .sidebar-title {
        font-size: 24px;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 20px;
        text-align: center;
    }
    
    .nav-container {
        display: flex;
        flex-direction: column;
        gap: 8px;
    }
    
    .stButton > button {
        width: 100%;
        padding: 12px 20px;
        margin: 5px 0;
        border: none;
        border-radius: 8px;
        background-color: #f0f2f6;
        color: #262730;
        font-size: 16px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for navigation
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'Image Upload'

# Initialize session state for uploaded images
if 'uploaded_images' not in st.session_state:
    st.session_state.uploaded_images = {}

# Sidebar navigation
st.sidebar.markdown('<div class="sidebar-title">Computer Vision</div>', unsafe_allow_html=True)

# Create navigation buttons
pages = ["Image Upload", "Edge Detection","Contour Images", "Torn Edge Extraction", 'Edge Matching']
for page in pages:
    button_class = "nav-button active" if st.session_state.current_page == page else "nav-button"
    
    if st.sidebar.button(page, key=f"nav_{page}", use_container_width=True):
        st.session_state.current_page = page

# Main content based on selected page
if st.session_state.current_page == "Image Upload":
    st.title("Torn Edge Detection Project")
    st.write("Upload two images below for torn edge analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Image 1: Left Side Image")
        image1 = st.file_uploader("Upload first image", type=["jpg", "png", "jpeg"], key="image1")
        if image1 is not None:
            st.session_state.uploaded_images['image1'] = image1
    
    with col2:
        st.subheader("Image 2: Right Side Image")
        image2 = st.file_uploader("Upload second image", type=["jpg", "png", "jpeg"], key="image2")
        if image2 is not None:
            st.session_state.uploaded_images['image2'] = image2
    showImage,analysisResults=st.columns(2)
    
    # Display the uploaded images
    if st.session_state.uploaded_images:
        st.subheader("Uploaded Images")
        display_col1, display_col2 = st.columns(2)
        
        if 'image1' in st.session_state.uploaded_images:
            img1 = Image.open(st.session_state.uploaded_images['image1'])
            display_col1.image(
                img1,
                caption="First Image",
                width=100,
            )
        
        if 'image2' in st.session_state.uploaded_images:
            img2 = Image.open(st.session_state.uploaded_images['image2'])
            display_col2.image(
                img2,
                caption="Second Image",
                width=100,
            )
    
    # Add quality assessment button
    if len(st.session_state.uploaded_images) >= 2:
        if st.button("Show Image Analysis", type="primary"):
            with st.spinner("Analyzing images..."):
                # Assess image quality for both images
                img1_result = assess_image_quality(st.session_state.uploaded_images['image1'], "Image 1")
                img2_result = assess_image_quality(st.session_state.uploaded_images['image2'], "Image 2")
                
                # Store results in session state
                st.session_state.image_analysis_results = {
                    'image1': img1_result,
                    'image2': img2_result
                }
                st.rerun()
    
    # Show analysis results if they exist
    if 'image_analysis_results' in st.session_state:
        img1_result = st.session_state.image_analysis_results['image1']
        img2_result = st.session_state.image_analysis_results['image2']
        
        # Prepare a table of the results
        table_data = {
            "Metric": [],
            "Image 1": [],
            "Image 2": []
        }
        
        for metric in ["Image", "Resolution", "Pixels", "Sharpness", "Contrast", "Noise", "Brightness"]:
            table_data["Metric"].append(metric)
            # Convert all values to strings to avoid Arrow conversion issues
            table_data["Image 1"].append(str(img1_result[metric]))
            table_data["Image 2"].append(str(img2_result[metric]))
        
        import pandas as pd
        df = pd.DataFrame(table_data)
        
        with st.container():
            st.markdown("### 🧪 Image Quality Analysis")
            st.markdown(
                """
                <div style="border: 1px solid #d3d3d3; padding: 20px; border-radius: 10px; background-color: #f9f9f9;">
                """,
                unsafe_allow_html=True
            )
            st.table(df.set_index("Metric"))  # Show table with Metric as index
            st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("### 📊 Analysis Results Available")
        st.success("Image analysis completed! You can now proceed to edge detection.")
        
        if st.button("Proceed to Edge Detection", type="secondary"):
            st.session_state.current_page = "Edge Detection"
            st.rerun()

elif st.session_state.current_page == "Edge Detection":
    st.title("Image Quality Assessment for Edge Detection")
    
    if len(st.session_state.uploaded_images) < 2:
        st.warning("Please upload both images first!")
        if st.button("Go back to Image Upload"):
            st.session_state.current_page = "Image Upload"
            st.rerun()
    else:
        output_dir = "output_images"
        
        # Read uploaded images
        left_img = Image.open(st.session_state.uploaded_images['image1'])
        right_img = Image.open(st.session_state.uploaded_images['image2'])
        
        # Assess quality for both images
        with st.spinner("Analyzing image quality..."):
            metrics = []
            
            # Check if we have stored analysis results
            if 'image_analysis_results' in st.session_state:
                # Use stored results
                img1_result = st.session_state.image_analysis_results['image1']
                img2_result = st.session_state.image_analysis_results['image2']
                
                # Add full processing for edge detection
                left_img = Image.open(st.session_state.uploaded_images['image1'])
                right_img = Image.open(st.session_state.uploaded_images['image2'])
                
                full_result1 = assess_image_quality(left_img, "Left_Image", output_dir)
                full_result2 = assess_image_quality(right_img, "Right_Image", output_dir)
                
                metrics = [full_result1, full_result2]
            else:
                # Run full analysis
                left_img = Image.open(st.session_state.uploaded_images['image1'])
                right_img = Image.open(st.session_state.uploaded_images['image2'])
                
                for img, name in [(left_img, "Left_Image"), (right_img, "Right_Image")]:
                    result = assess_image_quality(img, name, output_dir)
                    if result:
                        metrics.append(result)
        
        if not metrics:
            st.error("No images processed successfully.")
        else:
            # Display summary statistics
            st.subheader("Image Quality Summary")
            
            # Create a cleaner table display
            table_data = []
            for metric in metrics:
                table_data.append([
                    metric["Image"],
                    metric["Resolution"],
                    metric["Pixels"],
                    metric["Sharpness"],
                    metric["Contrast"],
                    metric["Noise"],
                    metric["Brightness"],
                    metric["Edge Density"]
                ])
            
            import pandas as pd
            df = pd.DataFrame(table_data, columns=[
                "Image", "Resolution", "Pixels", "Sharpness", 
                "Contrast", "Noise", "Brightness", "Edge Density"
            ])
            st.dataframe(df)
            # Visualize images and edges
            st.subheader("Processing Visualization")
            for metric in metrics:
                img_name = metric["Image"]
                st.write(f"**{img_name} Processing Steps:**")
                buf = visualize_edges(metric, img_name)
                st.image(buf, caption=f"Processed Images for {img_name}", use_container_width=True)
                st.write("")
            
            # Store metrics in session state for use in other pages
            st.session_state.image_metrics = metrics
            # Save edges separately in session state for Torn Edge Extraction
            st.session_state.processed_edges = {
                "left": metrics[0]["Images"]["edges"],
                "right": metrics[1]["Images"]["edges"]
            }

            # Navigation to next step
            if st.button("Proceed to Torn Edge Extraction", type="primary"):
                st.session_state.current_page = "Torn Edge Extraction"
                st.rerun()

elif st.session_state.current_page == "Contour Images":
    st.title("See Contour Images")
    if "processed_edges" not in st.session_state:
        st.warning("Please complete Edge Detection first.")
        if st.button("Back to Edge Detection"):
            st.session_state.current_page = "Edge Detection"
            st.rerun()
    else:
        left_edges = st.session_state.processed_edges["left"]
        right_edges = st.session_state.processed_edges["right"]
        inverted_left_edges = cv2.bitwise_not(left_edges)
        inverted_right_edges = cv2.bitwise_not(right_edges)

        # Show the edges
        col1, col2 = st.columns(2)
        with col1:
            st.image(inverted_left_edges, caption="Left Image Edges", width=100,clamp=True)
        with col2:
            st.image(inverted_right_edges, caption="Right Image Edges", width=100,clamp=True)

        st.success("Edges are ready for torn edge analysis.")


### Torn edge extraction
elif st.session_state.current_page == "Torn Edge Extraction":
    st.title("Torn Edge Detection")

    if "processed_edges" not in st.session_state:
        st.warning("Please complete edge detection first.")
        if st.button("Back to Edge Detection"):
            st.session_state.current_page = "Edge Detection"
            st.rerun()
    else:
        st.success("Edge images loaded. Ready to extract torn edges.")

        left_edges = st.session_state.processed_edges["left"]
        right_edges = st.session_state.processed_edges["right"]

        # Find contours
        contours_left, _ = cv2.findContours(left_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_right, _ = cv2.findContours(right_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours_left or not contours_right:
            st.error("Contours could not be found in one or both edge images.")
        else:
            # Use largest contour
            largest_left = max(contours_left, key=cv2.contourArea)
            largest_right = max(contours_right, key=cv2.contourArea)

            # Extract torn edges using your custom function
            left_edge_pts, right_edge_pts = extract_torn_edges(largest_left, largest_right, save_files=False)

            if left_edge_pts is not None and right_edge_pts is not None:
                st.subheader("Extracted Torn Edges")

                # Create black canvas and draw white edge points
                canvas_left = np.zeros_like(left_edges)
                canvas_right = np.zeros_like(right_edges)

                canvas_left_white=cv2.bitwise_not(canvas_left)
                canvas_right_white=cv2.bitwise_not(canvas_right)

                for pt in left_edge_pts.astype(int):
                    cv2.circle(canvas_left_white, tuple(pt), radius=2, color=0, thickness=2)
                for pt in right_edge_pts.astype(int):
                    cv2.circle(canvas_right_white, tuple(pt), radius=2, color=0, thickness=2)

                col1, col2 = st.columns(2)
                with col1:
                    st.image(canvas_left_white, caption="Left Torn Edge", width=100, clamp=True)
                with col2:
                    st.image(canvas_right_white, caption="Right Torn Edge", width=100, clamp=True)

                # Optionally store points in session for future use
                st.session_state.torn_edges = {
                    "left": left_edge_pts,
                    "right": right_edge_pts
                }

                st.success("Torn edges successfully extracted!")
            

elif st.session_state.current_page == 'Edge Matching':
    st.title("Edge Matching Matching Visualization")

    if "torn_edges" not in st.session_state:
        st.warning("Please extract torn edge points first.")
        if st.button("Back to Torn Edge Extraction"):
            st.session_state.current_page = "Torn Edge Extraction"
            st.rerun()
    else:
        left_edge_pts = st.session_state.torn_edges.get("left", None)
        right_edge_pts = st.session_state.torn_edges.get("right", None)

        if left_edge_pts is None or right_edge_pts is None:
            st.error("Torn edge points are missing.")
        else:
            # Normalize both point clouds (zero-mean unit scale)
            def normalize_points(points):
                centroid = np.mean(points, axis=0)
                points -= centroid
                scale = np.max(np.linalg.norm(points, axis=1))
                return points / scale if scale > 0 else points

            left_norm = normalize_points(left_edge_pts.copy())
            right_norm = normalize_points(right_edge_pts.copy())
            if left_norm.shape[1] == 2:
                left_norm = np.hstack((left_norm, np.zeros((left_norm.shape[0], 1))))
            if right_norm.shape[1] == 2:
                right_norm = np.hstack((right_norm, np.zeros((right_norm.shape[0], 1))))

            # Compute simple chamfer-like distance
            def chamfer_distance_numpy(src, tgt):
                nn = NearestNeighbors(n_neighbors=1).fit(tgt)
                dists, _ = nn.kneighbors(src)
                return np.mean(dists)

            chamfer =round( chamfer_distance_numpy(left_norm, right_norm) + chamfer_distance_numpy(right_norm, left_norm),2)

            # Compute overlap (points closer than threshold)
            def overlap_ratio(src, tgt, threshold=0.03):
                nn = NearestNeighbors(n_neighbors=1).fit(tgt)
                dists, _ = nn.kneighbors(src)
                return np.sum(dists < threshold) / len(src)

            overlap = overlap_ratio(left_norm, right_norm)

            # Visualize using plotly
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("3D Edge Point Visualization")
                fig_3d = go.Figure()
                fig_3d.add_trace(go.Scatter3d(
                    x=left_norm[:, 0], y=left_norm[:, 1], z=left_norm[:, 2],
                    mode='markers', marker=dict(size=3, color='red'), name='Left Edge'
                ))
                fig_3d.add_trace(go.Scatter3d(
                    x=right_norm[:, 0], y=right_norm[:, 1], z=right_norm[:, 2],
                    mode='markers', marker=dict(size=3, color='blue'), name='Right Edge'
                ))
                fig_3d.update_layout(height=500, title="3D Point Cloud")
                st.plotly_chart(fig_3d, use_container_width=True)

            with col2:
                st.subheader("2D Edge Point Visualization")
                fig_2d = go.Figure()
                fig_2d.add_trace(go.Scatter(
                    x=left_norm[:, 0], y=left_norm[:, 1],
                    mode='markers', marker=dict(size=5, color='red'), name='Left Edge'
                ))
                fig_2d.add_trace(go.Scatter(
                    x=right_norm[:, 0], y=right_norm[:, 1],
                    mode='markers', marker=dict(size=5, color='blue'), name='Right Edge'
                ))
                fig_2d.update_layout(
                    height=500,
                    title="2D Projection",
                    xaxis_title="X",
                    yaxis_title="Y"
                )
                st.plotly_chart(fig_2d, use_container_width=True)

            st.success("Matching metrics (based on raw alignment):")

            col1, col2 = st.columns(2)
            col1.metric("Chamfer (approx)", f"{chamfer:.6f}")
            col2.metric("Overlap Ratio", f"{overlap:.2%}")
            # Final Evaluation based on Chamfer and Overlap Ratio
        if chamfer <= 0.01 and overlap >= 0.9:
            st.success("Edge match is GOOD — High Overlap and Low Chamfer.")
        else:
            st.warning("Poor Match! Torn halves are not from the same document.")
