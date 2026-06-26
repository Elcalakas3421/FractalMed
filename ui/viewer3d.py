import numpy as np
import pyvista as pv

from scipy import ndimage
from skimage import measure


def crear_malla(mask):

    if np.sum(mask) == 0:
        return None

    verts, faces, normals, values = measure.marching_cubes(
        mask.astype(np.uint8),
        level=0.5
    )

    faces = np.hstack(
        (
            np.full((faces.shape[0], 1), 3),
            faces
        )
    ).astype(np.int32)

    mesh = pv.PolyData(
        verts,
        faces
    )

    mesh = mesh.smooth(
        n_iter=150,
        relaxation_factor=0.05
    )

    return mesh


def mostrar_modelo(volume, segmentation=None):

    if volume is None:
        print("No hay volumen cargado")
        return

    # =====================================
    # CEREBRO
    # =====================================

    threshold = np.percentile(
        volume,
        70
    )

    brain_mask = volume > threshold

    brain_mask = ndimage.binary_closing(
        brain_mask,
        iterations=2
    )

    brain_mask = ndimage.binary_fill_holes(
        brain_mask
    )

    brain_mesh = crear_malla(
        brain_mask
    )
    # =====================================
    # MÁSCARAS
    # =====================================

    edema_mesh = None
    tumor_mesh = None
    active_mesh = None

    if segmentation is not None:

        edema_mesh = crear_malla(
            segmentation == 1
        )

        tumor_mesh = crear_malla(
            segmentation == 2
        )

        active_mesh = crear_malla(
            segmentation == 4
        )

    # =====================================
    # ESTADÍSTICAS
    # =====================================

    print("\n===== FRACALMED 3D =====")

    print(
        "Volumen Cerebro:",
        np.sum(brain_mask)
    )

    if segmentation is not None:

        print(
            "Volumen Edema:",
            np.sum(segmentation == 1)
        )

        print(
            "Volumen Tumor:",
            np.sum(segmentation == 2)
        )

        print(
            "Volumen Tumor Activo:",
            np.sum(segmentation == 4)
        )

    # =====================================
    # PLOTTER
    # =====================================
    plotter = pv.Plotter()

    actors = {}

    # Cerebro

    if brain_mesh is not None:

        actors["brain"] = plotter.add_mesh(
            brain_mesh,
            color="lightgray",
            opacity=0.20,
            smooth_shading=True
        )

    # Edema

    if edema_mesh is not None:

        actors["edema"] = plotter.add_mesh(
            edema_mesh,
            color="blue",
            opacity=0.8,
            smooth_shading=True
        )

    # Tumor

    if tumor_mesh is not None:

        actors["tumor"] = plotter.add_mesh(
            tumor_mesh,
            color="yellow",
            opacity=0.85,
            smooth_shading=True
        )

    # Tumor activo

    if active_mesh is not None:

        actors["active"] = plotter.add_mesh(
            active_mesh,
            color="red",
            opacity=1.0,
            smooth_shading=True
        )

    # =====================================
    # FUNCIONES
    # =====================================

    def toggle(actor_name):

        if actor_name in actors:

            actor = actors[actor_name]

            actor.SetVisibility(
                not actor.GetVisibility()
            )

            plotter.render()

    # =====================================
    # ATAJOS
    # =====================================

    plotter.add_key_event(
        "1",
        lambda: toggle("brain")
    )

    plotter.add_key_event(
        "2",
        lambda: toggle("edema")
    )

    plotter.add_key_event(
        "3",
        lambda: toggle("tumor")
    )

    plotter.add_key_event(
        "4",
        lambda: toggle("active")
    )

    # Vistas

    plotter.add_key_event(
        "f",
        plotter.view_xy
    )

    plotter.add_key_event(
        "l",
        plotter.view_yz
    )

    plotter.add_key_event(
        "s",
        plotter.view_xz
    )

    plotter.add_key_event(
        "i",
        plotter.view_isometric
    )

    # STL

    def exportar():

        if brain_mesh is not None:
            brain_mesh.save(
                "brain.stl"
            )

        if active_mesh is not None:
            active_mesh.save(
                "tumor.stl"
            )

        print(
            "\nModelos STL exportados"
        )

    plotter.add_key_event(
        "e",
        exportar
    )

    # =====================================

    plotter.add_text(
        "1 Cerebro\n"
        "2 Edema\n"
        "3 Tumor\n"
        "4 Tumor Activo\n\n"
        "F Frontal\n"
        "L Lateral\n"
        "S Superior\n"
        "I Isometrica\n\n"
        "E Exportar STL",
        position="upper_left",
        font_size=10
    )

    plotter.add_legend(
    [
        ["Cerebro", "lightgray"],
        ["Edema", "blue"],
        ["Tumor", "yellow"],
        ["Tumor Activo", "red"]
    ]
)
    plotter.show()