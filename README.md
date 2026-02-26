# IA_Java – TP Introduction à l'IA par la pratique

Projet Java (Maven) réalisant un **pipeline de Machine Learning** pour la prédiction des **retards de livraison** et, en bonus, la **prédiction de la pluie**

---

## Sommaire

- [Contexte](#contexte)
- [Structure du code](#structure-du-code)
- [Prérequis et installation](#prérequis-et-installation)
- [Lancer les tests](#lancer-les-tests)
- [Problèmes rencontrés et solutions](#problèmes-rencontrés-et-solutions)
- [Problèmes possibles lors du TP et solutions](#problèmes-possibles-lors-du-tp-et-solutions)

---

## Contexte

### Objectifs pédagogiques

- Comprendre les bases de l’**intelligence artificielle** (IA classique vs IA générative, Machine Learning, Deep Learning).
- Mettre en œuvre un **pipeline ML complet** en Java : chargement des données, prétraitement, division train/test, entraînement, évaluation, sauvegarde du modèle, prédiction.
- Utiliser la bibliothèque **Tribuo** (Oracle Labs) pour la classification (régression logistique, arbre CART).

### Contexte d’utilisation : IA dans la logistique

- **Prévision des retards de livraison** (objectif principal du TP).
- Optimisation des tournées, maintenance prédictive, analyse de comportements (chauffeurs, flotte, trafic).
- Avantages : réduction des coûts, amélioration du service client, détection proactive des risques.

### Ce que fait ce projet

1. **TP principal – Prédiction des retards**  
   À partir des caractéristiques d’une course (heure de départ, distance, pluie, jour de la semaine, type de véhicule), le modèle prédit si la livraison sera **en retard** (oui/non).

2. **TP « Pour aller plus loin » – Prédiction de la pluie**  
   Un second modèle prédit la **pluie** (oui/non) à partir du **jour de la semaine** et du **retard**, avec un arbre de décision (CART) et interprétation de l’arbre de probabilités.

---

## Structure du code

```
IA_Java/
├── pom.xml                          # Dépendances Maven (Tribuo, JUnit 5, Mockito)
├── README.md                        # Ce fichier
├── src/
│   ├── main/
│   │   ├── java/tp_avancee_dev/
│   │   │   ├── App.java              # Point d'entrée classique (squelette)
│   │   │   └── HeureDepartPreprocessor.java  # Conversion heure_depart → heure_decimal
│   │   └── resources/
│   │       └── livraison_retards_dataset.csv # Données d'entraînement
│   └── test/
│       └── java/tp_avancee_dev/
│           ├── AppTest.java          # Test basique JUnit 5
│           └── LogistiqueLMIATests.java  # Pipeline complet du TP (tests ordonnés)
```

### Rôle des fichiers principaux

| Fichier | Rôle |
|--------|------|
| **HeureDepartPreprocessor** | Lit le CSV source, convertit la colonne `heure_depart` (ex. 08:30) en `heure_decimal` (ex. 8.5), écrit un nouveau CSV avec la colonne ajoutée. |
| **LogistiqueLMIATests** | Classe de tests JUnit 5 qui enchaîne toutes les étapes du TP : prétraitement, chargement, split 80/20, entraînement (retard puis pluie), évaluation, sauvegarde du modèle, prédictions, et interprétations. |
| **livraison_retards_dataset.csv** | Fichier fourni par le cours : colonnes `id_course`, `heure_depart`, `distance_km`, `pluie`, `jour_semaine`, `vehicule_type`, `retard`. |

### Déroulement des tests (ordre d’exécution)

Les tests dans `LogistiqueLMIATests` s’exécutent dans l’ordre grâce à `@Order(1)` … `@Order(8)` :

1. **prepareDatasets** : conversion `heure_depart` → `heure_decimal` (fichier converti créé).
2. **loadDatasets** : chargement du CSV converti avec Tribuo, affichage des premières lignes.
3. **splitTrainTest** : 80 % train, 20 % test (seed 42).
4. **training** : entraînement du modèle **retard** (LogisticRegression).
5. **evaluator** : accuracy, matrice de confusion, F1-score, interprétation des erreurs (retard).
6. **saveModel** : sérialisation du modèle retard dans `livraison_regressor.ser`.
7. **predictor** : rechargement du modèle et prédiction retard sur un exemple (distance, heure, pluie, jour, véhicule).
8. **pluiePipeline** : modèle **pluie** (CART), évaluation, arbre de probabilités, prédiction (Vendredi, retard=Oui).

---

## Prérequis et installation

- **Java 17** (ou supérieur).
- **Maven** (pour `mvn test`).
- **IDE** optionnel : IntelliJ IDEA ou Eclipse.

Cloner ou ouvrir le projet, puis à la racine :

```bash
mvn clean compile
```

Les dépendances (Tribuo, JUnit 5, Mockito) sont téléchargées automatiquement via le `pom.xml`.

---

## Lancer les tests

À la racine du projet :

```bash
mvn test
```

Pour lancer uniquement la classe du TP :

```bash
mvn test -Dtest=LogistiqueLMIATests
```

Dans l’IDE : clic droit sur `LogistiqueLMIATests.java` → **Run** (ou **Run Tests**). Les sorties (premières lignes, métriques, arbre, prédictions) s’affichent dans la console.

---

## Problèmes rencontrés et solutions



| Problème | Solution |
|--------------------------|----------|
| **Erreur « No such file » sur le fichier converti**  Le test `loadDatasets` (ordre 2) s’exécute avant ou sans que `prepareDatasets` (ordre 1) ait créé le fichier. | Ne pas désactiver le test `prepareDatasets`. Garder `@TestMethodOrder(MethodOrderer.OrderAnnotation.class)` et les `@Order` pour garder l’ordre 1 → 2 → … → 8. |
| **Heure_depart ne se parse pas**  Format d’heure dans le CSV différent de `H:mm` (ex. 8:00 au lieu de 08:00). | Le formatter `H:mm` accepte 1 ou 2 chiffres pour l’heure. Si tu as un autre format (ex. avec secondes), adapter le `DateTimeFormatter` dans `HeureDepartPreprocessor`. |
| **Modèle pluie : déséquilibre de classes**  Beaucoup plus de « oui » que « non » (ou l’inverse) pour la pluie. | En restant dans le cadre du TP : interpréter le F1-score et la matrice de confusion. Pour aller plus loin : suréchantillonnage, pondération des classes ou métriques ciblées (rappel sur la classe minoritaire). |


---

### 1. Prédiction incohérente ou erreur « unknown feature »

**Erreur :** À la prédiction, Tribuo signale une feature inconnue ou le résultat semble incohérent.


- Noms de features à la prédiction différents de ceux vus à l’entraînement (casse, typo, format).
- Feature manquante dans l’`Example` (oubli de `heure_decimal@value` ou `pluie@non`).

**Solutions :**
- Pour le **modèle retard**, fournir **toutes** les features utilisées à l’entraînement :  
  `distance_km@value`, `heure_decimal@value`, `pluie@non`, `jour_semaine@...`, `vehicule_type@...`.  
  Même format et même orthographe que dans `configFile()` (DoubleFieldProcessor / IdentityProcessor).
- Pour le **modèle pluie**, seulement : `jour_semaine@vendredi`, `retard@oui` (avec la même casse que dans les données).
- Décommenter temporairement dans le code du cours la ligne qui affiche les features attendues par le modèle (`getFeatureIDMap()`) pour comparer avec ton `Example`.

---

### 2. Évaluation : matrice de confusion ou F1 vide / bizarre

**Erreur :** Résultats d’évaluation vides, ou matrice incohérente.


- Jeu de test vide (split 80/20 avec peu de données ou seed qui met tout en train).
- Modèle non entraîné (variable `model` ou `pluieModel` null).
- Mauvais type de modèle (ex. régression au lieu de classification).

**Solutions :**
- Vérifier que le dataset a assez de lignes (ex. plusieurs dizaines). Avec 150 lignes, 80/20 donne 30 exemples de test.
- S’assurer que `training()` (et pour la pluie le `pluiePipeline`) s’exécutent bien avant `evaluator()` (ordre des tests).
- Utiliser `LabelEvaluator` et `LabelEvaluation` pour un modèle de **classification** (Label), pas un évaluateur de régression.

---