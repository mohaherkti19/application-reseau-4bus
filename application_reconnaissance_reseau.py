
import cv2
import numpy as np
import pytesseract
import sys
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk, simpledialog
from PIL import Image, ImageTk


# ============================================================
# CONFIGURATION DE TESSERACT
# ============================================================

DOSSIER_APPLICATION = Path(
    getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
)

TESSERACT_INCLUS = DOSSIER_APPLICATION / "tesseract" / "tesseract.exe"

if TESSERACT_INCLUS.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_INCLUS)


# ============================================================
# RECONNAISSANCE OCR
# ============================================================

def reconnaitre_chiffre_auto(zone):

    _, binary = cv2.threshold(
        zone, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidats = []

    for contour in contours:

        masque = np.zeros_like(binary)

        cv2.drawContours(
            masque, [contour], -1, 255, cv2.FILLED
        )

        candidats.append(masque)

    masque_total = np.zeros_like(binary)

    cv2.drawContours(
        masque_total, contours, -1, 255, cv2.FILLED
    )

    candidats.append(masque_total)

    resultats = []

    for masque in candidats:

        agrandi = cv2.resize(
            masque, None,
            fx=16, fy=16,
            interpolation=cv2.INTER_CUBIC
        )

        image = cv2.copyMakeBorder(
            agrandi, 60, 60, 60, 60,
            cv2.BORDER_CONSTANT, value=0
        )

        for psm in [10, 8, 13]:

            config = (
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist=1234"
            )

            texte = pytesseract.image_to_string(
                image, config=config
            ).strip()

            if texte in ["1", "2", "3", "4"]:
                resultats.append(int(texte))

    if not resultats:
        return None

    valeurs, comptes = np.unique(
        resultats, return_counts=True
    )

    meilleur = np.argmax(comptes)

    return int(valeurs[meilleur])


# ============================================================
# RECONNAISSANCE DE LA TOPOLOGIE
# ============================================================

def reconnaitre_topologie(chemin):

    img = cv2.imread(str(chemin))

    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)

    # 1. Détection des cercles

    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=30,
        param1=100, param2=30,
        minRadius=10, maxRadius=40
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)

    if len(circles) != 4:
        return None

    # 2. Reconnaissance des numéros

    numeros = []
    zones = []

    for x, y, r in circles:

        zone = gray[
            max(0, y-r):min(gray.shape[0], y+r),
            max(0, x-r):min(gray.shape[1], x+r)
        ]

        zones.append(zone)
        numeros.append(reconnaitre_chiffre_auto(zone))

    # 3. Correction OCR si un chiffre manque

    chiffres_valides = [n for n in numeros if n is not None]

    if sorted(chiffres_valides) != [1, 2, 3, 4]:

        if None not in numeros:

            manquants = set([1, 2, 3, 4]) - set(numeros)

            if len(manquants) == 1:

                chiffre_manquant = list(manquants)[0]

                candidats = [
                    n for n in numeros
                    if numeros.count(n) > 1
                ]

                for i, zone in enumerate(zones):

                    if numeros[i] not in candidats:
                        continue

                    agrandie = cv2.resize(
                        zone, None, fx=10, fy=10,
                        interpolation=cv2.INTER_CUBIC
                    )

                    _, binaire = cv2.threshold(
                        agrandie, 0, 255,
                        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                    )

                    binaire = cv2.copyMakeBorder(
                        binaire, 50, 50, 50, 50,
                        cv2.BORDER_CONSTANT, value=0
                    )

                    config = (
                        "--oem 3 --psm 10 "
                        "-c tessedit_char_whitelist=1234"
                    )

                    texte = pytesseract.image_to_string(
                        binaire, config=config
                    ).strip()

                    if texte == str(chiffre_manquant):
                        numeros[i] = chiffre_manquant
                        break

        if sorted(numeros) != [1, 2, 3, 4]:
            return None

    # 4. Associer les positions aux numéros

    sommets = {}

    for (x, y, r), numero in zip(circles, numeros):
        sommets[numero] = np.array([x, y], dtype=float)

    # 5. Détection des lignes

    edges = cv2.Canny(gray, 50, 150)

    mask = np.ones(gray.shape, dtype=np.uint8) * 255

    for x, y, r in circles:
        cv2.circle(mask, (x, y), r+5, 0, -1)

    edges_filtered = cv2.bitwise_and(
        edges, edges, mask=mask
    )

    lines = cv2.HoughLinesP(
        edges_filtered, 1, np.pi/180,
        threshold=20,
        minLineLength=15,
        maxLineGap=20
    )

    if lines is None:
        return [0, 0, 0, 0, 0, 0]

    # 6. Regroupement des segments

    groupes = []

    for ligne in lines:

        x1, y1, x2, y2 = map(int, ligne.flatten())

        angle = np.degrees(
            np.arctan2(y2-y1, x2-x1)
        ) % 180

        milieu = np.array([
            (x1+x2)/2,
            (y1+y2)/2
        ])

        direction = np.array([
            np.cos(np.radians(angle)),
            np.sin(np.radians(angle))
        ])

        normale = np.array([
            -direction[1],
            direction[0]
        ])

        position = np.dot(milieu, normale)

        place = False

        for groupe in groupes:

            diff_angle = abs(angle - groupe["angle"])

            diff_angle = min(diff_angle, 180-diff_angle)

            if (
                diff_angle <= 5
                and abs(position-groupe["position"]) <= 10
            ):

                groupe["segments"].append(
                    (x1, y1, x2, y2)
                )

                place = True
                break

        if not place:

            groupes.append({
                "angle": angle,
                "position": position,
                "segments": [(x1, y1, x2, y2)]
            })

    # 7. Fusion PCA

    lignes_fusionnees = []

    for groupe in groupes:

        points = []

        for x1, y1, x2, y2 in groupe["segments"]:
            points.extend([
                (x1, y1),
                (x2, y2)
            ])

        points = np.array(points, dtype=float)

        centre = np.mean(points, axis=0)

        _, _, vt = np.linalg.svd(
            points-centre,
            full_matrices=False
        )

        direction = vt[0]

        projections = (points-centre) @ direction

        debut = centre + projections.min()*direction
        fin = centre + projections.max()*direction

        lignes_fusionnees.append((debut, fin))

    # 8. Association des lignes aux paires de sommets

    connexions = set()

    paires = [
        (1, 2), (1, 3), (1, 4),
        (2, 3), (2, 4), (3, 4)
    ]

    for debut, fin in lignes_fusionnees:

        meilleure_paire = None
        meilleur_score = float("inf")

        for a, b in paires:

            A = sommets[a]
            B = sommets[b]

            score_direct = (
                np.linalg.norm(debut-A)
                + np.linalg.norm(fin-B)
            )

            score_inverse = (
                np.linalg.norm(debut-B)
                + np.linalg.norm(fin-A)
            )

            score = min(score_direct, score_inverse)

            if score < meilleur_score:
                meilleur_score = score
                meilleure_paire = (a, b)

        if meilleure_paire is not None:
            connexions.add(meilleure_paire)

    # 9. Construire le vecteur final

    resultat = []

    for paire in paires:
        resultat.append(
            1 if paire in connexions else 0
        )

    return resultat


# ============================================================
# INTERFACE GRAPHIQUE
# ============================================================

Paires = [
    (1, 2), (1, 3), (1, 4),
    (2, 3), (2, 4), (3, 4)
]


class ApplicationReconnaissance:

    def __init__(self, root):

        self.root = root
        self.root.title("Reconnaissance de réseaux électriques - 4 bus")
        self.root.geometry("950x680")
        self.root.minsize(800, 600)

        self.chemin_image = None
        self.photo = None

        self.types_bus = {}
        self.configuration_bus = {}
        self.resultat_topologie = None

        self.impedances = {}
        self.champs_impedances = {}

        self.parametres_bus = {}
        self.champs_parametres_bus = {}

        self.Ybus = None

        self.tensions_finales = None
        self.resultats_gauss_seidel = {}
        self.historique_gauss_seidel = []

        titre = tk.Label(
            root,
            text="Reconnaissance d'un réseau électrique à 4 sommets",
            font=("Arial", 18, "bold")
        )
        titre.pack(pady=15)

        description = tk.Label(
            root,
            text="Sélectionnez une image pour détecter automatiquement les connexions.",
            font=("Arial", 11)
        )
        description.pack(pady=5)

        barre = tk.Frame(root)
        barre.pack(pady=12)

        self.bouton_image = tk.Button(
            barre,
            text="Choisir une image",
            command=self.choisir_image,
            font=("Arial", 12, "bold"),
            padx=18,
            pady=9
        )
        self.bouton_image.pack(side=tk.LEFT, padx=8)

        self.bouton_analyser = tk.Button(
            barre,
            text="Détecter les connexions",
            command=self.analyser_image,
            font=("Arial", 12, "bold"),
            padx=18,
            pady=9,
            state=tk.DISABLED
        )
        self.bouton_analyser.pack(side=tk.LEFT, padx=8)

        contenu = tk.Frame(root)
        contenu.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        cadre_image = tk.LabelFrame(
            contenu, text="Image sélectionnée",
            font=("Arial", 11, "bold"), padx=10, pady=10
        )
        cadre_image.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.zone_image = tk.Label(
            cadre_image,
            text="Aucune image sélectionnée",
            bg="#eeeeee",
            width=48,
            height=24
        )
        self.zone_image.pack(fill=tk.BOTH, expand=True)

        cadre_resultat = tk.LabelFrame(
            contenu, text="Résultat de la détection",
            font=("Arial", 11, "bold"), padx=15, pady=10
        )
        cadre_resultat.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        self.etat = tk.Label(
            cadre_resultat,
            text="En attente d'une image",
            font=("Arial", 11, "bold"),
            wraplength=260
        )
        self.etat.pack(pady=(5, 15))

        tk.Label(
            cadre_resultat,
            text="Connexions détectées :",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", pady=(5, 8))

        self.lignes_resultat = []

        for a, b in Paires:

            ligne = tk.Frame(cadre_resultat)
            ligne.pack(fill=tk.X, pady=5)

            tk.Label(
                ligne, text=f"Bus {a} — Bus {b}",
                font=("Arial", 11), width=15, anchor="w"
            ).pack(side=tk.LEFT)

            valeur = tk.Label(
                ligne, text="—",
                font=("Arial", 11, "bold"), width=12
            )
            valeur.pack(side=tk.RIGHT)

            self.lignes_resultat.append(valeur)

        self.resume = tk.Label(
            cadre_resultat,
            text="",
            font=("Arial", 10),
            justify=tk.LEFT,
            wraplength=260
        )
        self.resume.pack(anchor="w", pady=20)

        pied = tk.Label(
            root,
            text="Algorithme de détection : OpenCV + Tesseract OCR",
            font=("Arial", 9),
            fg="gray"
        )
        pied.pack(pady=8)

    # ========================================================
    # CHOISIR UNE IMAGE
    # ========================================================

    def choisir_image(self):

        chemin = filedialog.askopenfilename(
            title="Choisir une image du réseau électrique",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp"),
                ("Tous les fichiers", "*.*")
            ]
        )

        if not chemin:
            return

        self.chemin_image = chemin

        try:

            image = Image.open(chemin).convert("RGB")
            image.thumbnail((520, 480))

            self.photo = ImageTk.PhotoImage(image)

            self.zone_image.configure(
                image=self.photo,
                text=""
            )

            self.etat.configure(
                text=f"Image chargée :\n{Path(chemin).name}"
            )

            self.bouton_analyser.configure(state=tk.NORMAL)

            self.resume.configure(text="")

            for valeur in self.lignes_resultat:
                valeur.configure(text="—", fg="black")

        except Exception as erreur:

            messagebox.showerror(
                "Erreur",
                f"Impossible d'ouvrir cette image.\n{erreur}"
            )

    # ========================================================
    # ANALYSER L'IMAGE
    # ========================================================

    def analyser_image(self):

        if not self.chemin_image:

            messagebox.showwarning(
                "Attention",
                "Choisissez d'abord une image."
            )

            return

        try:

            resultat = reconnaitre_topologie(self.chemin_image)

            if resultat is None:

                self.etat.configure(text="Détection impossible")

                self.resume.configure(
                    text=(
                        "Le programme n'a pas pu reconnaître correctement "
                        "les quatre sommets numérotés. Vérifiez la qualité "
                        "et la disposition de l'image."
                    )
                )

                for valeur in self.lignes_resultat:
                    valeur.configure(text="Non détectée", fg="red")

                return

            if len(resultat) != 6:

                raise ValueError(
                    "Le résultat de détection ne contient pas 6 connexions."
                )

            nombre = sum(int(x) for x in resultat)

            self.etat.configure(text="Analyse terminée")

            for i, present in enumerate(resultat):

                if int(present) == 1:

                    self.lignes_resultat[i].configure(
                        text="Présente",
                        fg="green"
                    )

                else:

                    self.lignes_resultat[i].configure(
                        text="Absente",
                        fg="red"
                    )

            self.resume.configure(
                text=(
                    f"Nombre de connexions détectées : {nombre}/6\n\n"
                    "Vecteur des connexions :\n"
                    f"{list(map(int, resultat))}"
                )
            )

            self.resultat_topologie = list(map(int, resultat))

            self.ouvrir_configuration_bus()

        except pytesseract.TesseractNotFoundError:

            messagebox.showerror(
                "Tesseract introuvable",
                "Tesseract OCR n'est pas installé ou son chemin n'est pas "
                "configuré. Installez Tesseract OCR puis relancez l'application."
            )

        except Exception as erreur:

            messagebox.showerror(
                "Erreur pendant l'analyse",
                str(erreur)
            )

    # ========================================================
    # CONFIGURATION DES TYPES DE BUS
    # ========================================================

    def ouvrir_configuration_bus(self):

        fenetre = tk.Toplevel(self.root)

        fenetre.title("Configuration des bus")
        fenetre.geometry("420x350")
        fenetre.resizable(False, False)

        fenetre.transient(self.root)
        fenetre.grab_set()

        tk.Label(
            fenetre,
            text="Configuration des types de bus",
            font=("Arial", 14, "bold")
        ).pack(pady=15)

        tk.Label(
            fenetre,
            text="Choisissez le type de chaque bus :",
            font=("Arial", 10)
        ).pack(pady=5)

        self.types_bus = {}

        types = ["Slack", "PQ", "PV"]
        types_initiaux = ["Slack", "PQ", "PQ", "PV"]

        for numero in range(1, 5):

            cadre = tk.Frame(fenetre)
            cadre.pack(pady=8)

            tk.Label(
                cadre,
                text=f"Bus {numero} :",
                width=12,
                anchor="w",
                font=("Arial", 11)
            ).pack(side=tk.LEFT)

            choix = ttk.Combobox(
                cadre,
                values=types,
                state="readonly",
                width=15
            )

            choix.pack(side=tk.LEFT)
            choix.set(types_initiaux[numero - 1])

            self.types_bus[numero] = choix

        tk.Button(
            fenetre,
            text="Valider",
            command=lambda: self.valider_configuration_bus(fenetre),
            font=("Arial", 11, "bold"),
            padx=20,
            pady=7
        ).pack(pady=20)

    # ========================================================
    # VALIDATION DES TYPES DE BUS
    # ========================================================

    def valider_configuration_bus(self, fenetre):

        configuration = {}

        for numero in range(1, 5):
            configuration[numero] = self.types_bus[numero].get()

        nombre_slack = list(configuration.values()).count("Slack")

        if nombre_slack != 1:

            messagebox.showerror(
                "Configuration incorrecte",
                "Le réseau doit avoir exactement un seul bus Slack.",
                parent=fenetre
            )

            return

        self.configuration_bus = configuration

        fenetre.destroy()

        self.ouvrir_saisie_parametres_bus()

    # ========================================================
    # SAISIE DES PARAMETRES ELECTRIQUES DES BUS
    # ========================================================

    def ouvrir_saisie_parametres_bus(self):

        fenetre = tk.Toplevel(self.root)

        fenetre.title("Paramètres électriques des bus")
        fenetre.geometry("700x530")
        fenetre.minsize(650, 450)

        fenetre.transient(self.root)
        fenetre.grab_set()

        tk.Label(
            fenetre,
            text="Paramètres électriques des 4 bus",
            font=("Arial", 16, "bold")
        ).pack(pady=15)

        tk.Label(
            fenetre,
            text="P, Q et V en p.u. — Angle en degrés",
            font=("Arial", 10)
        ).pack(pady=5)

        tk.Label(
            fenetre,
            text="Production : positive (+) | Consommation : négative (-)",
            font=("Arial", 10, "bold"),
            fg="blue"
        ).pack(pady=5)

        zone_exterieure = tk.Frame(fenetre)
        zone_exterieure.pack(
            fill=tk.BOTH,
            expand=True,
            padx=15,
            pady=10
        )

        canvas = tk.Canvas(zone_exterieure)

        scrollbar = ttk.Scrollbar(
            zone_exterieure,
            orient="vertical",
            command=canvas.yview
        )

        cadre = tk.Frame(canvas)

        cadre.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window(
            (0, 0),
            window=cadre,
            anchor="nw"
        )

        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.champs_parametres_bus = {}

        for numero in range(1, 5):

            type_bus = self.configuration_bus[numero]

            cadre_bus = tk.LabelFrame(
                cadre,
                text=f"Bus {numero} - {type_bus}",
                font=("Arial", 11, "bold"),
                padx=10,
                pady=10
            )

            cadre_bus.pack(fill=tk.X, pady=7, padx=5)

            champs = {}

            if type_bus == "Slack":

                tk.Label(
                    cadre_bus,
                    text="Tension V (p.u.) :"
                ).grid(row=0, column=0, padx=10, pady=5)

                champ_V = tk.Entry(
                    cadre_bus,
                    width=15,
                    justify="center"
                )

                champ_V.grid(row=0, column=1, padx=10)

                tk.Label(
                    cadre_bus,
                    text="Angle δ (degrés) :"
                ).grid(row=0, column=2, padx=10, pady=5)

                champ_angle = tk.Entry(
                    cadre_bus,
                    width=15,
                    justify="center"
                )

                champ_angle.grid(row=0, column=3, padx=10)

                champ_V.insert(0, "1.0")
                champ_angle.insert(0, "0")

                champs["V"] = champ_V
                champs["angle"] = champ_angle

            elif type_bus == "PQ":

                tk.Label(
                    cadre_bus,
                    text="Puissance active P (p.u.) :"
                ).grid(row=0, column=0, padx=10, pady=5)

                champ_P = tk.Entry(
                    cadre_bus,
                    width=15,
                    justify="center"
                )

                champ_P.grid(row=0, column=1, padx=10)

                tk.Label(
                    cadre_bus,
                    text="Puissance réactive Q (p.u.) :"
                ).grid(row=0, column=2, padx=10, pady=5)

                champ_Q = tk.Entry(
                    cadre_bus,
                    width=15,
                    justify="center"
                )

                champ_Q.grid(row=0, column=3, padx=10)

                champs["P"] = champ_P
                champs["Q"] = champ_Q

            elif type_bus == "PV":

                tk.Label(
                    cadre_bus,
                    text="Puissance active P (p.u.) :"
                ).grid(row=0, column=0, padx=10, pady=5)

                champ_P = tk.Entry(
                    cadre_bus,
                    width=15,
                    justify="center"
                )

                champ_P.grid(row=0, column=1, padx=10)

                tk.Label(
                    cadre_bus,
                    text="Tension V (p.u.) :"
                ).grid(row=0, column=2, padx=10, pady=5)

                champ_V = tk.Entry(
                    cadre_bus,
                    width=15,
                    justify="center"
                )

                champ_V.grid(row=0, column=3, padx=10)

                champs["P"] = champ_P
                champs["V"] = champ_V

            self.champs_parametres_bus[numero] = champs

        tk.Button(
            fenetre,
            text="Valider les paramètres",
            command=lambda: self.valider_parametres_bus(fenetre),
            font=("Arial", 11, "bold"),
            padx=20,
            pady=8
        ).pack(pady=15)

    # ========================================================
    # VALIDATION DES PARAMETRES ELECTRIQUES
    # ========================================================

    def valider_parametres_bus(self, fenetre):

        nouveaux_parametres = {}

        for numero in range(1, 5):

            type_bus = self.configuration_bus[numero]

            champs = self.champs_parametres_bus[numero]

            parametres = {
                "type": type_bus
            }

            for nom, champ in champs.items():

                texte = champ.get().strip().replace(",", ".")

                if not texte:

                    messagebox.showerror(
                        "Valeur manquante",
                        f"Veuillez saisir {nom} pour le bus {numero}.",
                        parent=fenetre
                    )

                    return

                try:
                    valeur = float(texte)

                except ValueError:

                    messagebox.showerror(
                        "Valeur incorrecte",
                        f"La valeur {nom} du bus {numero} doit être numérique.",
                        parent=fenetre
                    )

                    return

                if not np.isfinite(valeur):

                    messagebox.showerror(
                        "Valeur incorrecte",
                        f"La valeur {nom} du bus {numero} doit être finie.",
                        parent=fenetre
                    )

                    return

                parametres[nom] = valeur

            if "V" in parametres and parametres["V"] <= 0:

                messagebox.showerror(
                    "Tension incorrecte",
                    f"La tension du bus {numero} doit être supérieure à zéro.",
                    parent=fenetre
                )

                return

            nouveaux_parametres[numero] = parametres

        self.parametres_bus = nouveaux_parametres

        fenetre.destroy()

        self.ouvrir_saisie_impedances()

    # ========================================================
    # SAISIE DES IMPEDANCES R ET X
    # ========================================================

    def ouvrir_saisie_impedances(self):

        fenetre = tk.Toplevel(self.root)

        fenetre.title("Saisie des impédances")
        fenetre.geometry("570x450")
        fenetre.minsize(500, 300)

        fenetre.transient(self.root)
        fenetre.grab_set()

        tk.Label(
            fenetre,
            text="Impédances des lignes électriques",
            font=("Arial", 15, "bold")
        ).pack(pady=15)

        tk.Label(
            fenetre,
            text="Saisissez R et X en valeurs p.u. pour chaque connexion détectée.",
            font=("Arial", 10)
        ).pack(pady=5)

        zone_exterieure = tk.Frame(fenetre)
        zone_exterieure.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        canvas = tk.Canvas(zone_exterieure)

        scrollbar = ttk.Scrollbar(
            zone_exterieure,
            orient="vertical",
            command=canvas.yview
        )

        cadre_lignes = tk.Frame(canvas)

        cadre_lignes.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window(
            (0, 0),
            window=cadre_lignes,
            anchor="nw"
        )

        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        tk.Label(
            cadre_lignes,
            text="Connexion",
            font=("Arial", 10, "bold"),
            width=18
        ).grid(row=0, column=0, padx=5, pady=8)

        tk.Label(
            cadre_lignes,
            text="R (p.u.)",
            font=("Arial", 10, "bold"),
            width=12
        ).grid(row=0, column=1, padx=5, pady=8)

        tk.Label(
            cadre_lignes,
            text="X (p.u.)",
            font=("Arial", 10, "bold"),
            width=12
        ).grid(row=0, column=2, padx=5, pady=8)

        self.champs_impedances = {}

        ligne = 1

        for i, paire in enumerate(Paires):

            if self.resultat_topologie[i] != 1:
                continue

            a, b = paire

            tk.Label(
                cadre_lignes,
                text=f"Bus {a} - Bus {b}",
                font=("Arial", 10)
            ).grid(row=ligne, column=0, padx=5, pady=8)

            champ_R = tk.Entry(
                cadre_lignes,
                width=14,
                justify="center"
            )

            champ_R.grid(row=ligne, column=1, padx=5, pady=8)

            champ_X = tk.Entry(
                cadre_lignes,
                width=14,
                justify="center"
            )

            champ_X.grid(row=ligne, column=2, padx=5, pady=8)

            self.champs_impedances[paire] = (
                champ_R,
                champ_X
            )

            ligne += 1

        if ligne == 1:

            tk.Label(
                cadre_lignes,
                text="Aucune connexion détectée.",
                font=("Arial", 11),
                fg="red"
            ).grid(
                row=1, column=0,
                columnspan=3, pady=20
            )

        tk.Button(
            fenetre,
            text="Valider les impédances",
            command=lambda: self.valider_impedances(fenetre),
            font=("Arial", 11, "bold"),
            padx=15,
            pady=8
        ).pack(pady=15)

    # ========================================================
    # CALCUL DE LA MATRICE YBUS
    # ========================================================

    def calculer_Ybus(self):

        Y = np.zeros((4, 4), dtype=complex)

        for (a, b), valeurs in self.impedances.items():

            R = valeurs["R"]
            X = valeurs["X"]

            Z = complex(R, X)

            if Z == 0:
                raise ValueError(
                    f"Impédance nulle pour la liaison {a}-{b}."
                )

            y = 1 / Z

            i = a - 1
            j = b - 1

            Y[i, i] += y
            Y[j, j] += y

            Y[i, j] -= y
            Y[j, i] -= y

        self.Ybus = Y

        return Y

    # ========================================================
    # FORMATAGE DES NOMBRES COMPLEXES
    # ========================================================

    def formater_complexe(self, nombre):

        partie_reelle = nombre.real
        partie_imaginaire = nombre.imag

        if abs(partie_reelle) < 0.00005:
            partie_reelle = 0.0

        if abs(partie_imaginaire) < 0.00005:
            partie_imaginaire = 0.0

        signe = "+" if partie_imaginaire >= 0 else "-"

        return (
            f"{partie_reelle:.4f} "
            f"{signe} j{abs(partie_imaginaire):.4f}"
        )

    # ========================================================
    # AFFICHAGE DE LA MATRICE YBUS
    # ========================================================

    def ouvrir_fenetre_Ybus(self):

        Y = self.Ybus

        fenetre = tk.Toplevel(self.root)

        fenetre.title("Matrice Ybus")
        fenetre.geometry("850x440")
        fenetre.minsize(750, 380)

        fenetre.transient(self.root)

        tk.Label(
            fenetre,
            text="Matrice des admittances nodales Ybus",
            font=("Arial", 16, "bold")
        ).pack(pady=15)

        tk.Label(
            fenetre,
            text="Valeurs complexes en p.u.",
            font=("Arial", 10)
        ).pack(pady=5)

        cadre_tableau = tk.Frame(fenetre)
        cadre_tableau.pack(padx=15, pady=15, expand=True)

        tk.Label(
            cadre_tableau,
            text="Ybus",
            font=("Arial", 10, "bold"),
            width=12,
            relief="ridge",
            bg="#d9eaf7"
        ).grid(row=0, column=0, sticky="nsew")

        for j in range(4):

            tk.Label(
                cadre_tableau,
                text=f"Bus {j+1}",
                font=("Arial", 10, "bold"),
                width=23,
                relief="ridge",
                bg="#d9eaf7"
            ).grid(
                row=0,
                column=j+1,
                sticky="nsew"
            )

        for i in range(4):

            tk.Label(
                cadre_tableau,
                text=f"Bus {i+1}",
                font=("Arial", 10, "bold"),
                width=12,
                relief="ridge",
                bg="#d9eaf7"
            ).grid(
                row=i+1,
                column=0,
                sticky="nsew"
            )

            for j in range(4):

                valeur = self.formater_complexe(Y[i, j])

                tk.Label(
                    cadre_tableau,
                    text=valeur,
                    font=("Consolas", 10),
                    width=23,
                    relief="ridge",
                    padx=4,
                    pady=10,
                    bg="#f5f5f5"
                ).grid(
                    row=i+1,
                    column=j+1,
                    sticky="nsew"
                )

        nombre_lignes = len(self.impedances)

        tk.Label(
            fenetre,
            text=(
                f"Nombre de connexions utilisées : {nombre_lignes}\n"
                "Matrice calculée à partir des impédances saisies."
            ),
            font=("Arial", 10),
            justify=tk.CENTER
        ).pack(pady=5)

        cadre_boutons = tk.Frame(fenetre)
        cadre_boutons.pack(pady=12)

        tk.Button(
            cadre_boutons,
            text="Lancer Gauss-Seidel",
            command=self.executer_gauss_seidel,
            font=("Arial", 11, "bold"),
            bg="#d9ead3",
            padx=20,
            pady=8
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            cadre_boutons,
            text="Fermer",
            command=fenetre.destroy,
            font=("Arial", 10, "bold"),
            padx=25,
            pady=8
        ).pack(side=tk.LEFT, padx=10)

    # ========================================================
    # EXECUTION DE GAUSS-SEIDEL AVEC HISTORIQUE
    # ========================================================

    def executer_gauss_seidel(self):

        try:

            if self.Ybus is None:
                raise ValueError("La matrice Ybus n'est pas disponible.")

            Y = self.Ybus

            if Y.shape != (4, 4):
                raise ValueError("Ybus doit être une matrice 4x4.")

            if not np.all(np.isfinite(Y)):
                raise ValueError("Ybus contient des valeurs invalides.")

            # ---------------------------------------------
            # SAISIE DE EPSILON
            # ---------------------------------------------

            epsilon_texte = simpledialog.askstring(
                "Précision de Gauss-Seidel",
                "Saisissez epsilon :\n\n"
                "Exemples :\n"
                "0.0001 = 10^-4\n"
                "0.000001 = 10^-6\n"
                "0.00000001 = 10^-8",
                initialvalue="0.000001",
                parent=self.root
            )

            if epsilon_texte is None:
                return

            try:
                epsilon = float(epsilon_texte.replace(",", "."))
            except ValueError:
                raise ValueError("Epsilon doit être un nombre valide.")

            if not np.isfinite(epsilon) or epsilon <= 0:
                raise ValueError("Epsilon doit être strictement positif.")

            nombre_max_iterations = 1000

            # ---------------------------------------------
            # IDENTIFICATION DU BUS SLACK
            # ---------------------------------------------

            bus_slack = None

            for numero in range(1, 5):

                if self.parametres_bus[numero]["type"] == "Slack":
                    bus_slack = numero
                    break

            if bus_slack is None:
                raise ValueError("Aucun bus Slack n'est défini.")

            # ---------------------------------------------
            # INITIALISATION DES TENSIONS
            # ---------------------------------------------

            V = np.zeros(4, dtype=complex)

            for numero in range(1, 5):

                i = numero - 1
                param = self.parametres_bus[numero]
                type_bus = param["type"]

                if type_bus == "Slack":

                    module = param["V"]
                    angle = np.radians(param["angle"])

                    V[i] = module * np.exp(1j * angle)

                elif type_bus == "PQ":

                    V[i] = 1.0 + 0j

                elif type_bus == "PV":

                    V[i] = param["V"] + 0j

                else:
                    raise ValueError(
                        f"Type de bus inconnu pour le bus {numero}."
                    )

                if abs(Y[i, i]) < 1e-12:
                    raise ValueError(
                        f"Terme diagonal nul pour le bus {numero}."
                    )

            # ---------------------------------------------
            # HISTORIQUE
            # ---------------------------------------------

            historique = []

            convergence = False
            erreur = float("inf")
            iteration_finale = 0

            # =============================================
            # BOUCLE PRINCIPALE
            # =============================================

            for iteration in range(1, nombre_max_iterations + 1):

                V_ancien = V.copy()

                # Parcours des quatre bus
                for numero in range(1, 5):

                    i = numero - 1

                    param = self.parametres_bus[numero]
                    type_bus = param["type"]

                    # -------------------------------------
                    # BUS SLACK
                    # -------------------------------------

                    if type_bus == "Slack":
                        continue

                    # -------------------------------------
                    # BUS PQ
                    # -------------------------------------

                    if type_bus == "PQ":

                        P = param["P"]
                        Q = param["Q"]

                        somme = 0j

                        for j in range(4):

                            if j != i:
                                somme += Y[i, j] * V[j]

                        V[i] = (
                            (P - 1j * Q) / np.conj(V_ancien[i])
                            - somme
                        ) / Y[i, i]

                    # -------------------------------------
                    # BUS PV
                    # -------------------------------------

                    elif type_bus == "PV":

                        P = param["P"]

                        # Calcul de Q avec les tensions disponibles
                        courant = np.dot(Y[i, :], V)

                        Q = -np.imag(
                            np.conj(V_ancien[i]) * courant
                        )

                        # Calcul de la tension temporaire
                        somme = 0j

                        for j in range(4):

                            if j != i:
                                somme += Y[i, j] * V[j]

                        V_temp = (
                            (P - 1j * Q) / np.conj(V_ancien[i])
                            - somme
                        ) / Y[i, i]

                        module_temp = abs(V_temp)

                        if module_temp < 1e-12:
                            raise ValueError(
                                f"Tension temporaire nulle au bus {numero}."
                            )

                        module_impose = param["V"]

                        V[i] = (
                            module_impose * V_temp / module_temp
                        )

                # -----------------------------------------
                # ERREUR DE CONVERGENCE
                # -----------------------------------------

                erreur = float(np.max(np.abs(V - V_ancien)))

                if not np.all(np.isfinite(V)):
                    raise ValueError(
                        "Une tension invalide a été obtenue."
                    )

                iteration_finale = iteration

                # -----------------------------------------
                # CALCUL DE P ET Q DE TOUS LES BUS
                # A LA FIN DE L'ITERATION
                # -----------------------------------------

                resultats_iteration = {}

                for numero in range(1, 5):

                    i = numero - 1

                    courant = np.dot(Y[i, :], V)

                    puissance = V[i] * np.conj(courant)

                    P_calcule = float(puissance.real)
                    Q_calcule = float(puissance.imag)

                    resultats_iteration[numero] = {
                        "type": self.parametres_bus[numero]["type"],
                        "V": float(abs(V[i])),
                        "angle": float(np.degrees(np.angle(V[i]))),
                        "P": P_calcule,
                        "Q": Q_calcule
                    }

                # Sauvegarde de l'itération
                historique.append({
                    "iteration": iteration,
                    "erreur": erreur,
                    "resultats": resultats_iteration
                })

                # -----------------------------------------
                # TEST DE CONVERGENCE
                # -----------------------------------------

                if erreur < epsilon:

                    convergence = True
                    break

            # ---------------------------------------------
            # SAUVEGARDE DES RESULTATS
            # ---------------------------------------------

            self.tensions_finales = V.copy()

            self.resultats_gauss_seidel = historique[-1]["resultats"]

            self.historique_gauss_seidel = historique

            # ---------------------------------------------
            # AFFICHAGE DU BILAN
            # ---------------------------------------------

            self.ouvrir_fenetre_resultats_gauss_seidel(
                historique,
                convergence,
                iteration_finale,
                erreur,
                epsilon,
                nombre_max_iterations
            )

        except Exception as erreur:

            messagebox.showerror(
                "Erreur Gauss-Seidel",
                str(erreur),
                parent=self.root
            )

    # ========================================================
    # AFFICHAGE DU BILAN COMPLET DES ITERATIONS
    # ========================================================

    def ouvrir_fenetre_resultats_gauss_seidel(
        self,
        historique,
        convergence,
        iterations,
        erreur,
        epsilon,
        nombre_max_iterations
    ):

        fenetre = tk.Toplevel(self.root)

        fenetre.title("Bilan détaillé - Gauss-Seidel")
        fenetre.geometry("1250x700")
        fenetre.minsize(950, 550)

        fenetre.transient(self.root)

        tk.Label(
            fenetre,
            text="Bilan détaillé de la méthode de Gauss-Seidel",
            font=("Arial", 16, "bold")
        ).pack(pady=12)

        # ---------------------------------------------
        # BILAN DE CONVERGENCE
        # ---------------------------------------------

        cadre_bilan = tk.LabelFrame(
            fenetre,
            text="Bilan de convergence",
            font=("Arial", 11, "bold"),
            padx=15,
            pady=10
        )

        cadre_bilan.pack(fill=tk.X, padx=15, pady=8)

        if convergence:

            texte = "CONVERGENCE ATTEINTE"
            couleur = "green"

        else:

            texte = "CONVERGENCE NON ATTEINTE"
            couleur = "red"

        tk.Label(
            cadre_bilan,
            text=texte,
            font=("Arial", 12, "bold"),
            fg=couleur
        ).grid(row=0, column=0, columnspan=4, pady=5)

        tk.Label(
            cadre_bilan,
            text=f"Nombre total d'itérations : {iterations}",
            font=("Arial", 10, "bold")
        ).grid(row=1, column=0, padx=15, pady=5)

        tk.Label(
            cadre_bilan,
            text=f"Epsilon demandé : {epsilon:.2e}",
            font=("Arial", 10)
        ).grid(row=1, column=1, padx=15, pady=5)

        tk.Label(
            cadre_bilan,
            text=f"Erreur finale : {erreur:.8e}",
            font=("Arial", 10)
        ).grid(row=1, column=2, padx=15, pady=5)

        tk.Label(
            cadre_bilan,
            text=f"Maximum : {nombre_max_iterations}",
            font=("Arial", 10)
        ).grid(row=1, column=3, padx=15, pady=5)

        # ---------------------------------------------
        # TABLEAU DES ITERATIONS
        # ---------------------------------------------

        cadre_tableau = tk.LabelFrame(
            fenetre,
            text="Évolution des grandeurs à chaque itération",
            font=("Arial", 11, "bold"),
            padx=10,
            pady=10
        )

        cadre_tableau.pack(
            fill=tk.BOTH,
            expand=True,
            padx=15,
            pady=8
        )

        colonnes = (
            "iteration",
            "bus",
            "type",
            "V",
            "angle",
            "P",
            "Q",
            "erreur"
        )

        tableau = ttk.Treeview(
            cadre_tableau,
            columns=colonnes,
            show="headings",
            height=15
        )

        tableau.heading("iteration", text="Itération")
        tableau.heading("bus", text="Bus")
        tableau.heading("type", text="Type")
        tableau.heading("V", text="V (p.u.)")
        tableau.heading("angle", text="Angle (°)")
        tableau.heading("P", text="P (p.u.)")
        tableau.heading("Q", text="Q (p.u.)")
        tableau.heading("erreur", text="Erreur max")

        tableau.column("iteration", width=90, anchor="center")
        tableau.column("bus", width=60, anchor="center")
        tableau.column("type", width=90, anchor="center")
        tableau.column("V", width=130, anchor="center")
        tableau.column("angle", width=130, anchor="center")
        tableau.column("P", width=130, anchor="center")
        tableau.column("Q", width=130, anchor="center")
        tableau.column("erreur", width=150, anchor="center")

        scrollbar_verticale = ttk.Scrollbar(
            cadre_tableau,
            orient="vertical",
            command=tableau.yview
        )

        scrollbar_horizontale = ttk.Scrollbar(
            cadre_tableau,
            orient="horizontal",
            command=tableau.xview
        )

        tableau.configure(
            yscrollcommand=scrollbar_verticale.set,
            xscrollcommand=scrollbar_horizontale.set
        )

        tableau.grid(row=0, column=0, sticky="nsew")
        scrollbar_verticale.grid(row=0, column=1, sticky="ns")
        scrollbar_horizontale.grid(row=1, column=0, sticky="ew")

        cadre_tableau.rowconfigure(0, weight=1)
        cadre_tableau.columnconfigure(0, weight=1)

        # ---------------------------------------------
        # REMPLISSAGE DU TABLEAU
        # ---------------------------------------------

        for bilan in historique:

            numero_iteration = bilan["iteration"]
            erreur_iteration = bilan["erreur"]

            for numero in range(1, 5):

                resultat = bilan["resultats"][numero]

                tableau.insert(
                    "",
                    tk.END,
                    values=(
                        numero_iteration,
                        numero,
                        resultat["type"],
                        f'{resultat["V"]:.8f}',
                        f'{resultat["angle"]:.6f}',
                        f'{resultat["P"]:.8f}',
                        f'{resultat["Q"]:.8f}',
                        f'{erreur_iteration:.3e}'
                    )
                )

        elements = tableau.get_children()

        if elements:
            tableau.see(elements[-1])

        # ---------------------------------------------
        # BOUTON FERMER
        # ---------------------------------------------

        tk.Button(
            fenetre,
            text="Fermer",
            command=fenetre.destroy,
            font=("Arial", 10, "bold"),
            padx=30,
            pady=7
        ).pack(pady=10)

    # ========================================================
    # VALIDATION DES IMPEDANCES
    # ========================================================

    def valider_impedances(self, fenetre):

        nouvelles_impedances = {}

        for paire, champs in self.champs_impedances.items():

            champ_R, champ_X = champs

            texte_R = champ_R.get().strip().replace(",", ".")
            texte_X = champ_X.get().strip().replace(",", ".")

            if not texte_R or not texte_X:

                messagebox.showerror(
                    "Valeur manquante",
                    f"Veuillez remplir R et X pour la connexion {paire[0]}-{paire[1]}.",
                    parent=fenetre
                )

                return

            try:

                R = float(texte_R)
                X = float(texte_X)

            except ValueError:

                messagebox.showerror(
                    "Valeur incorrecte",
                    f"R et X doivent être des nombres pour la connexion {paire[0]}-{paire[1]}.",
                    parent=fenetre
                )

                return

            if not np.isfinite(R) or not np.isfinite(X):

                messagebox.showerror(
                    "Valeur incorrecte",
                    "Les valeurs doivent être des nombres finis.",
                    parent=fenetre
                )

                return

            if R < 0:

                messagebox.showerror(
                    "Valeur incorrecte",
                    f"La résistance R ne peut pas être négative pour la connexion {paire[0]}-{paire[1]}.",
                    parent=fenetre
                )

                return

            if R == 0 and X == 0:

                messagebox.showerror(
                    "Impédance nulle",
                    f"R et X ne peuvent pas être tous les deux nuls pour la connexion {paire[0]}-{paire[1]}.",
                    parent=fenetre
                )

                return

            nouvelles_impedances[paire] = {
                "R": R,
                "X": X
            }

        self.impedances = nouvelles_impedances

        # Calculer Ybus

        try:

            self.calculer_Ybus()

        except Exception as erreur:

            messagebox.showerror(
                "Erreur de calcul Ybus",
                str(erreur),
                parent=fenetre
            )

            return

        fenetre.destroy()

        self.ouvrir_fenetre_Ybus()


# ============================================================
# LANCEMENT DE L'APPLICATION
# ============================================================

if __name__ == "__main__":

    fenetre = tk.Tk()

    application = ApplicationReconnaissance(fenetre)

    fenetre.mainloop()
