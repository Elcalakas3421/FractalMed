import os
import customtkinter as ctk
import numpy as np
from PIL import Image

from utils import resource_path

from src.image_loader import (
    load_nifti_volume,
    normalize_image
)

from src.metrics import (
    tumor_metrics,
    irregularity_index
)

from src.fractal import fractal_dimension

from src.classifier import (
    calculate_fai,
    classify
)

from src.volumetric_analysis import analyze_volume


class FractalMedApp(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("FractalMed - Brain Tumor Analysis")
        self.geometry("1800x1000")

        self.volume = None
        self.segmentation_volume = None

        self.current_patient = None

        self.dataset_path = resource_path(
        "data/Pre-operative_TCGA_GBM_NIfTI_and_Segmentations"
        )


        # ==================================================
        # TITULO
        # ==================================================

        self.title_label = ctk.CTkLabel(
            self,
            text="FractalMed",
                    font=("Arial", 36, "bold")
                )

        self.title_label.pack(pady=20)

                # ==================================================
                # PACIENTE
        # ==================================================

        # ==================================================
        # PANEL PRINCIPAL
        # ==================================================

        self.main_frame = ctk.CTkFrame(self)

        self.main_frame.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        self.main_frame.grid_columnconfigure(0, weight=4)
        self.main_frame.grid_columnconfigure(1, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        # ==================================================
        # PANEL MRI
        # ==================================================

        self.left_panel = ctk.CTkFrame(
            self.main_frame
        )

        self.left_panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10,
            pady=10
        )

        # ----------------------------------
        # IMAGEN MRI
        # ----------------------------------

        self.image_label = ctk.CTkLabel(
            self.left_panel,
            text=""
        )

        self.image_label.pack(
            expand=True,
            fill="both"
        )
        legend_frame = ctk.CTkFrame(
    self.left_panel,
    fg_color="transparent"
)
        legend_frame = ctk.CTkFrame(
    self.left_panel,
    fg_color="transparent"
)

        legend_frame.pack(pady=10)

        ctk.CTkLabel(
            legend_frame,
            text="■ Tumor activo (ET)",
            text_color=("red", "red"),
            font=("Arial", 14)
        ).pack(anchor="w")

        ctk.CTkLabel(
            legend_frame,
            text="■ Edema (ED)",
            text_color=("yellow", "yellow"),
            font=("Arial", 14)
        ).pack(anchor="w")

        ctk.CTkLabel(
            legend_frame,
            text="■ Necrosis (NCR)",
            text_color=("dodgerblue", "dodgerblue"),
            font=("Arial", 14)
        ).pack(anchor="w")
        
        # ----------------------------------
        # CORTE
        # ----------------------------------

        self.slice_label = ctk.CTkLabel(
            self.left_panel,
            text="Corte: 0/0",
            font=("Arial", 14)
        )

        self.slice_label.pack(
            pady=(10, 5)
        )

        # ----------------------------------
        # SLIDER
        # ----------------------------------
        
        self.btn_3d = ctk.CTkButton(
            self.left_panel,
            text="Vista 3D",
            command=self.abrir_vista_3d
        )

        self.btn_3d.pack(
            fill="x",
            padx=10,
            pady=10
        )
        self.slice_slider = ctk.CTkSlider(
            self.left_panel,
            from_=0,
            to=100,
            command=self.change_slice
        )

        self.slice_slider.pack(
            fill="x",
            padx=30,
            pady=(0, 20)
        )

        # ==================================================
        # PANEL DERECHO
        # ==================================================

        self.right_panel = ctk.CTkFrame(
            self.main_frame
        )

        self.right_panel.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=10,
            pady=10
        )

        # PACIENTE

        ctk.CTkLabel(
            self.right_panel,
            text="Paciente"
        ).pack(
            pady=(20, 5)
        )

        self.patient_combo = ctk.CTkComboBox(
            self.right_panel,
            values=[],
            command=self.load_patient
        )

        self.patient_combo.pack(
            fill="x",
            padx=10
        )

        # MODALIDAD

        ctk.CTkLabel(
            self.right_panel,
            text="Modalidad"
        ).pack(
            pady=(20, 5)
        )

        self.modality_combo = ctk.CTkComboBox(
            self.right_panel,
            values=[
                "FLAIR",
                "T1",
                "T1GD",
                "T2"
            ],
            command=self.change_modality
        )

        self.modality_combo.pack(
            fill="x",
            padx=10
        )

        # SEGMENTACION

        self.show_segmentation = ctk.BooleanVar(
            value=True
        )

        self.seg_checkbox = ctk.CTkCheckBox(
            self.right_panel,
            text="Mostrar Segmentación",
            variable=self.show_segmentation,
            command=self.refresh_slice
        )

        self.seg_checkbox.pack(
            pady=15
        )

        # ANALISIS

        self.analyze_button = ctk.CTkButton(
            self.right_panel,
            text="Analizar Tumor Completo",
            height=40,
            command=self.run_volume_analysis
        )

        self.analyze_button.pack(
            fill="x",
            padx=10,
            pady=10
        )

        # RESULTADOS

        ctk.CTkLabel(
            self.right_panel,
            text="Resultados",
            font=("Arial", 18, "bold")
        ).pack(
            pady=(20, 10)
        )

        self.result_box = ctk.CTkTextbox(
            self.right_panel,
            width=350,
            height=600,
            font=("Consolas", 14)
        )

        self.result_box.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        self.result_box.insert(
            "1.0",
            "FractalMed iniciado..."
        )
# ======================================
# CARGAR DATASET
# ======================================

        self.load_patient_list()
    # ======================================================
    # RESULTADOS
    # ======================================================

    def update_results(self, text):

        self.result_box.delete(
            "1.0",
            "end"
        )

        self.result_box.insert(
            "1.0",
            text
        )

    # ======================================================
    # PACIENTES
    # ======================================================

    def load_patient_list(self):

        patients = sorted([

            p for p in os.listdir(self.dataset_path)

            if os.path.isdir(
                os.path.join(
                    self.dataset_path,
                    p
                )
            )
        ])

        self.patient_combo.configure(
            values=patients
        )

        if patients:

            self.patient_combo.set(
                patients[0]
            )

            self.modality_combo.set(
                "FLAIR"
            )

            self.load_patient(
                patients[0]
            )

    # ======================================================
    # CARGAR PACIENTE
    # ======================================================

    def load_patient(self, patient):

        self.current_patient = patient

        self.load_selected_modality()

    # ======================================================
    # MODALIDAD
    # ======================================================

    def change_modality(self, modality):

        self.load_selected_modality()

    # ======================================================
    # CARGA MRI
    # ======================================================

    def load_selected_modality(self):

        patient_folder = os.path.join(
            self.dataset_path,
            self.current_patient
        )

        modality = self.modality_combo.get()

        selected_file = None
        segmentation_file = None

        for file in os.listdir(patient_folder):

            lower = file.lower()

            if "glistrboost" in lower:
                segmentation_file = file

            if modality == "FLAIR" and "flair" in lower:
                selected_file = file

            elif modality == "T1GD" and "t1gd" in lower:
                selected_file = file

            elif modality == "T1" and "_t1." in lower:
                selected_file = file

            elif modality == "T2" and "_t2." in lower:
                selected_file = file

        if selected_file is None:
            return

        self.volume = load_nifti_volume(
            os.path.join(
                patient_folder,
                selected_file
            )
        )

        if segmentation_file:

            self.segmentation_volume = (
                load_nifti_volume(
                    os.path.join(
                        patient_folder,
                        segmentation_file
                    )
                )
            )

        max_slice = self.volume.shape[2] - 1

        self.slice_slider.configure(
            to=max_slice
        )

        middle = max_slice // 2

        self.slice_slider.set(
            middle
        )

        self.change_slice(
            middle
        )

    # ======================================================
    # REFRESH
    # ======================================================

    def refresh_slice(self):

        self.change_slice(
            self.slice_slider.get()
        )

    # ======================================================
    # CAMBIO DE CORTE
    # ======================================================

    def change_slice(self, value):

        if self.volume is None:
            return

        idx = int(float(value))

        image = self.volume[:, :, idx]

        image = normalize_image(
            image
        )

        display = image.copy()

        # ==========================================
        # SEGMENTACIÓN MULTICOLOR
        # ==========================================

        if (
            self.show_segmentation.get()
            and
            self.segmentation_volume is not None
        ):

            seg = self.segmentation_volume[:, :, idx]

            rgb = Image.fromarray(
                display
            ).convert("RGB")

            rgb_np = np.array(rgb)

            # Etiqueta 1
            rgb_np[seg == 1] = [
                0, 0, 255
            ]

            # Etiqueta 2
            rgb_np[seg == 2] = [
                255, 255, 0
            ]

            # Etiqueta 4
            rgb_np[seg == 4] = [
                255, 0, 0
            ]

            display = Image.fromarray(
                rgb_np
            )

        else:

            display = Image.fromarray(
                display
            )

        self.show_image(
            display
        )

        self.calculate_metrics(
            idx
        )

        self.slice_label.configure(
            text=
            f"Corte: {idx}/{self.volume.shape[2]-1}"
        )

        # =====================================
        # ETIQUETA 1 -> NECROSIS
        # Azul
        # =====================================

        rgb_np[seg == 1] = [0, 0, 255]

        # =====================================
        # ETIQUETA 2 -> EDEMA
        # Amarillo
        # =====================================

        rgb_np[seg == 2] = [255, 255, 0]

        # =====================================
        # ETIQUETA 4 -> TUMOR ACTIVO
        # Rojo
        # =====================================

        rgb_np[seg == 4] = [255, 0, 0]  

        display = Image.fromarray(rgb_np)

        self.show_image(display)

        self.calculate_metrics(idx)

        self.slice_label.configure(
            text=f"Corte: {idx}/{self.volume.shape[2]-1}"
        )

    # ======================================================
    # MOSTRAR IMAGEN
    # ======================================================

    def show_image(self, image):

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        image.thumbnail(
        (1300, 900)
        )

        ctk_image = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=image.size
        )

        self.image_label.configure(
            image=ctk_image
        )

        self.image_label.image = ctk_image

    # ======================================================
    # ANALISIS CORTE
    # ======================================================

    def calculate_metrics(self, idx):

        if self.segmentation_volume is None:
            return

        seg = self.segmentation_volume[:, :, idx]

        mask = (seg > 0).astype("uint8") * 255

        area, perimeter = tumor_metrics(mask)

        irregularity = irregularity_index(
            area,
            perimeter
        )

        fd = fractal_dimension(mask)

        fai = calculate_fai(
            fd,
            area,
            perimeter
        )

        risk = classify(fai)

        self.update_results(

            f"Paciente: {self.current_patient}\n"
            f"Modalidad: {self.modality_combo.get()}\n\n"

            f"Área Tumoral: {area:.2f}\n"
            f"Perímetro: {perimeter:.2f}\n"
            f"Irregularidad: {irregularity:.4f}\n"
            f"FD 2D: {fd:.4f}\n"
            f"FAI Corte: {fai:.4f}\n"
            f"Complejidad: {risk}"
        )

    # ======================================================
    # ANALISIS 3D
    # ======================================================

    def run_volume_analysis(self):

        if self.segmentation_volume is None:
            return

        result = analyze_volume(
            self.segmentation_volume
        )

        self.update_results(

            f"PACIENTE: {self.current_patient}\n\n"

            f"Volumen Tumoral: "
            f"{result['volume_voxels']} voxels\n\n"

            f"Área Media: "
            f"{result['mean_area']:.2f}\n"

            f"Área Máxima: "
            f"{result['max_area']:.2f}\n\n"

            f"Perímetro Medio: "
            f"{result['mean_perimeter']:.2f}\n\n"

            f"FD Media 2D: "
            f"{result['mean_fd']:.4f}\n"

            f"FD Máxima 2D: "
            f"{result['max_fd']:.4f}\n\n"

            f"FD 3D: "
            f"{result['fd3d']:.4f}\n\n"

            f"Irregularidad Media: "
            f"{result['mean_irregularity']:.4f}\n\n"

            f"FAI Global: "
            f"{result['fai']:.4f}\n\n"

            f"Agresividad Estimada: "
            f"{result['risk']}"
        )
    def abrir_vista_3d(self):

        print(type(self.volume))
        print(self.volume.shape)

        if self.segmentation_volume is not None:
            print("Segmentación encontrada")
            print(self.segmentation_volume.shape)
            print(np.unique(self.segmentation_volume))

        from ui.viewer3d import mostrar_modelo
        mostrar_modelo(
    self.volume,
    self.segmentation_volume
)