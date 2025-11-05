import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class SugarcaneDiseaseDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Sugarcane Leaf Disease Detector")
        self.root.geometry("800x650")
        self.root.configure(bg="#f0f0f0")
        self.root.resizable(True, True)
        
        # Set icon and theme
        self.set_theme()
        
        # Class labels
        self.class_labels = ['Bacterial Blight', 'Healthy', 'Mosaic', 'Red Rot', 'Rust', 'Yellow Leaf']
        self.class_descriptions = {
            'Bacterial Blight': "Bacterial blight causes water-soaked lesions that turn yellowish with age. Treatment involves copper-based bactericides and removing infected plants.",
            'Healthy': "This leaf appears healthy with no visible signs of disease.",
            'Mosaic': "Mosaic disease shows yellow-green mottling patterns. Control by using resistant varieties and removing infected plants.",
            'Red Rot': "Red rot causes reddish discoloration inside stems. Treat with fungicides and use disease-free planting material.",
            'Rust': "Rust appears as orange-brown pustules. Control with fungicides and resistant varieties.",
            'Yellow Leaf': "Yellow leaf syndrome causes midrib and leaf yellowing. Manage with virus-free seedcane and resistant varieties."
        }
        
        # Load model
        try:
            model_path = r"C:\Users\MANASVI\Downloads\archive (3)\Sugarcane_leafs\sugarcane_leaf_disease_model_v2_1.keras"
            if os.path.exists(model_path):
                self.model = load_model(model_path)
                print("Model loaded successfully!")
            else:
                self.model = None
                messagebox.showwarning("Model Not Found", f"Model file not found at {model_path}. Please select model file.")
                self.load_model_manually()
        except Exception as e:
            self.model = None
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            
        # Initialize variables
        self.current_image_path = None
        self.prediction_results = None
        
        # Create main frames
        self.create_frames()
        
        # Create widgets
        self.create_widgets()

    def set_theme(self):
        # Configure styles
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('TButton', font=('Arial', 11), background='#2E8B57', foreground='black')
        style.configure('TFrame', background='#f0f0f0')
        style.configure('TLabel', background='#f0f0f0', font=('Arial', 11))
        style.configure('Header.TLabel', font=('Arial', 16, 'bold'), background='#f0f0f0')
        style.configure('Result.TLabel', font=('Arial', 12, 'bold'), background='#f0f0f0')
        style.configure('Info.TLabel', font=('Arial', 10), background='#f0f0f0', wraplength=350)

    def load_model_manually(self):
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Keras Model", "*.keras *.h5")]
        )
        if file_path:
            try:
                self.model = load_model(file_path)
                messagebox.showinfo("Success", "Model loaded successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def create_frames(self):
        # Header frame
        self.header_frame = ttk.Frame(self.root)
        self.header_frame.pack(fill='x', padx=20, pady=10)
        
        # Main content frame with two columns
        self.content_frame = ttk.Frame(self.root)
        self.content_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left column - image display
        self.left_frame = ttk.Frame(self.content_frame)
        self.left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Right column - results and information
        self.right_frame = ttk.Frame(self.content_frame)
        self.right_frame.pack(side='right', fill='both', expand=True, padx=(10, 0))
        
        # Bottom frame for buttons
        self.bottom_frame = ttk.Frame(self.root)
        self.bottom_frame.pack(fill='x', padx=20, pady=10)

    def create_widgets(self):
        # Header
        ttk.Label(
            self.header_frame, 
            text="Sugarcane Leaf Disease Detector", 
            style='Header.TLabel'
        ).pack(pady=10)
        
        # Left frame - Image display
        self.image_frame = ttk.Frame(self.left_frame, borderwidth=2, relief='groove')
        self.image_frame.pack(fill='both', expand=True, pady=5)
        
        self.panel = ttk.Label(self.image_frame)
        self.panel.pack(padx=10, pady=10)
        
        self.placeholder_text = ttk.Label(
            self.image_frame, 
            text="Upload an image to analyze", 
            style='Info.TLabel'
        )
        self.placeholder_text.pack(pady=100)
        
        # Right frame - Results
        self.result_frame = ttk.Frame(self.right_frame)
        self.result_frame.pack(fill='x', pady=5)
        
        ttk.Label(
            self.result_frame, 
            text="Prediction Results", 
            style='Header.TLabel'
        ).pack(anchor='w', pady=(0, 10))
        
        self.result_label = ttk.Label(
            self.result_frame, 
            text="No image analyzed yet", 
            style='Result.TLabel'
        )
        self.result_label.pack(anchor='w', pady=5)
        
        self.confidence_frame = ttk.Frame(self.right_frame)
        self.confidence_frame.pack(fill='both', expand=True, pady=5)
        
        # Disease information section
        self.info_frame = ttk.Frame(self.right_frame)
        self.info_frame.pack(fill='x', pady=10)
        
        ttk.Label(
            self.info_frame, 
            text="Disease Information", 
            style='Header.TLabel'
        ).pack(anchor='w', pady=(0, 10))
        
        self.info_label = ttk.Label(
            self.info_frame, 
            text="Select an image to see disease information", 
            style='Info.TLabel', 
            wraplength=350
        )
        self.info_label.pack(anchor='w', pady=5, fill='x')
        
        # Bottom frame - Buttons
        self.upload_btn = ttk.Button(
            self.bottom_frame, 
            text="Upload Image", 
            command=self.select_image
        )
        self.upload_btn.pack(side='left', padx=5)
        
        self.clear_btn = ttk.Button(
            self.bottom_frame, 
            text="Clear", 
            command=self.clear_display
        )
        self.clear_btn.pack(side='left', padx=5)
        
        self.help_btn = ttk.Button(
            self.bottom_frame, 
            text="Help", 
            command=self.show_help
        )
        self.help_btn.pack(side='right', padx=5)

    def select_image(self):
        if self.model is None:
            messagebox.showwarning("Warning", "No model loaded. Please restart the application.")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if not file_path:
            return
            
        self.current_image_path = file_path
        self.process_image(file_path)

    def process_image(self, img_path):
        try:
            # Load and display the image
            img = Image.open(img_path)
            img_width, img_height = img.size
            
            # Calculate aspect ratio for resizing
            max_size = 400
            scale = min(max_size / img_width, max_size / img_height)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            display_img = img.resize((new_width, new_height))
            img_tk = ImageTk.PhotoImage(display_img)
            
            self.panel.config(image=img_tk)
            self.panel.image = img_tk
            self.placeholder_text.pack_forget()
            
            # Predict disease
            self.prediction_results = self.predict_disease(img_path)
            self.display_results()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image: {str(e)}")

    def predict_disease(self, img_path):
        # Preprocess image
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize
        
        # Make prediction
        prediction = self.model.predict(img_array)
        predicted_class = np.argmax(prediction[0])
        confidence = float(prediction[0][predicted_class]) * 100
        
        # Return all class probabilities for visualization
        return {
            'predicted_class': self.class_labels[predicted_class],
            'confidence': confidence,
            'probabilities': {self.class_labels[i]: float(prediction[0][i]) * 100 for i in range(len(self.class_labels))}
        }

    def display_results(self):
        if not self.prediction_results:
            return
            
        # Update result label
        result = self.prediction_results
        self.result_label.config(
            text=f"Predicted Disease: {result['predicted_class']}\nConfidence: {result['confidence']:.2f}%"
        )
        
        # Update disease information
        disease_info = self.class_descriptions.get(result['predicted_class'], "No information available")
        self.info_label.config(text=disease_info)
        
        # Create bar chart for probabilities
        self.create_bar_chart()

    def create_bar_chart(self):
        # Clear previous chart if exists
        for widget in self.confidence_frame.winfo_children():
            widget.destroy()
            
        # Create figure for bar chart
        fig, ax = plt.subplots(figsize=(5, 3), dpi=100)
        
        # Sort probabilities
        probs = self.prediction_results['probabilities']
        labels = list(probs.keys())
        values = list(probs.values())
        
        # Get indices for sorted values (descending)
        sorted_indices = np.argsort(values)[::-1]
        sorted_labels = [labels[i] for i in sorted_indices]
        sorted_values = [values[i] for i in sorted_indices]
        
        # Create horizontal bar chart
        colors = ['#2E8B57' if label == self.prediction_results['predicted_class'] else '#CCCCCC' 
                 for label in sorted_labels]
        
        ax.barh(sorted_labels, sorted_values, color=colors)
        ax.set_xlabel('Confidence (%)')
        ax.set_title('Disease Probability')
        ax.set_xlim(0, 100)
        
        # Add percentage values
        for i, v in enumerate(sorted_values):
            ax.text(v + 1, i, f"{v:.1f}%", va='center')
        
        plt.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.confidence_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)

    def clear_display(self):
        # Reset image display
        self.panel.config(image="")
        self.placeholder_text.pack(pady=100)
        
        # Reset result labels
        self.result_label.config(text="No image analyzed yet")
        self.info_label.config(text="Select an image to see disease information")
        
        # Clear chart
        for widget in self.confidence_frame.winfo_children():
            widget.destroy()
            
        # Reset variables
        self.current_image_path = None
        self.prediction_results = None
        
        # Remove temp file if exists
        if os.path.exists("temp_capture.jpg"):
            try:
                os.remove("temp_capture.jpg")
            except:
                pass

    def show_help(self):
        help_text = """
        Sugarcane Leaf Disease Detector Help
        
        This application helps identify diseases in sugarcane leaves using machine learning.
        
        How to use:
        1. Click "Upload Image" to select a leaf image from your computer
        2. View the prediction results and disease information
        3. Click "Clear" to reset and analyze another image
        
        Detectable Diseases:
        - Bacterial Blight
        - Healthy (no disease)
        - Mosaic
        - Red Rot
        - Rust
        - Yellow Leaf
        
        For best results, use clear, well-lit images of individual leaves.
        """
        
        help_window = tk.Toplevel(self.root)
        help_window.title("Help")
        help_window.geometry("500x400")
        
        text_widget = tk.Text(help_window, wrap='word', padx=10, pady=10)
        text_widget.pack(fill='both', expand=True)
        text_widget.insert('1.0', help_text)
        text_widget.config(state='disabled')
        
        close_btn = ttk.Button(help_window, text="Close", command=help_window.destroy)
        close_btn.pack(pady=10)

if __name__ == "__main__":
    try:
        root = tk.Tk()
        app = SugarcaneDiseaseDetector(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("Critical Error", f"An unexpected error occurred: {str(e)}")