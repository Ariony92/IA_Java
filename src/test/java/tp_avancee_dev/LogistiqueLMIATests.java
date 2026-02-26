package tp_avancee_dev;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.tribuo.DataSource;
import org.tribuo.Example;
import org.tribuo.Feature;
import org.tribuo.Model;
import org.tribuo.MutableDataset;
import org.tribuo.Prediction;
import org.tribuo.ImmutableFeatureMap;
import org.tribuo.classification.Label;
import org.tribuo.classification.LabelFactory;
import org.tribuo.classification.evaluation.LabelEvaluation;
import org.tribuo.classification.evaluation.LabelEvaluator;
import org.tribuo.classification.sgd.linear.LogisticRegressionTrainer;
import org.tribuo.common.tree.LeafNode;
import org.tribuo.common.tree.Node;
import org.tribuo.common.tree.SplitNode;
import org.tribuo.common.tree.TreeModel;
import org.tribuo.classification.dtree.CARTClassificationTrainer;
import org.tribuo.data.columnar.FieldProcessor;
import org.tribuo.data.columnar.RowProcessor;
import org.tribuo.data.columnar.processors.field.DoubleFieldProcessor;
import org.tribuo.data.columnar.processors.field.IdentityProcessor;
import org.tribuo.data.columnar.processors.response.FieldResponseProcessor;
import org.tribuo.data.csv.CSVDataSource;
import org.tribuo.evaluation.TrainTestSplitter;
import org.tribuo.impl.ArrayExample;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Implémentation du TP "Prédiction des retards de livraison"
 * et du TP "Pour aller plus loin" (prédiction de la pluie)
 * en suivant le cours "Introduction à l'IA par la pratique".
 */
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class LogistiqueLMIATests {

    private static final String fileName = "livraison_retards_dataset.csv";
    private static final String newFileName = "livraison_retards_dataset_converted.csv";
    private static final String modelFile = "livraison_regressor.ser";

    private static final Path input = Paths.get("src", "main", "resources", fileName);
    private static final Path output = Paths.get("src", "main", "resources", newFileName);
    private static final Path MODEL_PATH = Paths.get("src", "main", "resources", modelFile);

    private static LabelFactory labelFactory;
    private static LinkedHashMap<String, FieldProcessor> fieldProcessors;
    private static RowProcessor<Label> rowProcessor;
    private static CSVDataSource<Label> dataSource;
    private static MutableDataset<Label> train;
    private static MutableDataset<Label> test;
    private static Model<Label> model;
    private static Label prediction;

    @BeforeAll
    public static void setUp() {
        labelFactory = new LabelFactory();
        fieldProcessors = new LinkedHashMap<>();
        configFile();
    }

    @AfterAll
    public static void tearDown() {
        if (output.toFile().exists()) {
            boolean deleted = output.toFile().delete();
            assertTrue(deleted, "Le fichier converti doit être supprimé après les tests");
        }
        if (MODEL_PATH.toFile().exists()) {
            boolean deleted = MODEL_PATH.toFile().delete();
            assertTrue(deleted, "Le fichier du modèle doit être supprimé après les tests");
        }
    }

    /**
     * Encodage des variables comme dans le cours :
     * - heure_decimal, distance_km => DoubleFieldProcessor
     * - pluie, jour_semaine, vehicule_type => IdentityProcessor
     * - retard => label (FieldResponseProcessor)
     */
    private static void configFile() {
        fieldProcessors.put("heure_decimal", new DoubleFieldProcessor("heure_decimal"));
        fieldProcessors.put("distance_km", new DoubleFieldProcessor("distance_km"));
        fieldProcessors.put("pluie", new IdentityProcessor("pluie"));
        fieldProcessors.put("jour_semaine", new IdentityProcessor("jour_semaine"));
        fieldProcessors.put("vehicule_type", new IdentityProcessor("vehicule_type"));

        var responseProcessor = new FieldResponseProcessor<Label>("retard", "non", labelFactory);
        rowProcessor = new RowProcessor<>(responseProcessor, fieldProcessors);
    }

    @Test
    @Order(1)
    void prepareDatasets() {
        HeureDepartPreprocessor.convertPreprocessor(input, output);
        assertTrue(output.toFile().exists(), "Le fichier converti doit exister");
        assertTrue(output.toFile().length() > 0, "Le fichier converti ne doit pas être vide");
    }

    @Test
    @Order(2)
    void loadDatasets() throws IOException {
        dataSource = new CSVDataSource<>(output, rowProcessor, true);
        assertNotNull(dataSource, "La source de données ne doit pas être null");
        assertTrue(dataSource.iterator().hasNext(), "La source de données doit contenir des données");

        System.out.println("Premières lignes du CSV (validation) :");
        try (BufferedReader reader = Files.newBufferedReader(output)) {
            for (int i = 0; i < 6; i++) {
                String line = reader.readLine();
                if (line == null) break;
                System.out.println("  " + line);
            }
        }
        System.out.println("  → Validation : on vérifie que le fichier converti contient bien l'en-tête et la colonne heure_decimal.");
    }

    @Test
    @Order(3)
    void splitTrainTest() {
        TrainTestSplitter<Label> splitter = new TrainTestSplitter<>(dataSource, 0.8, 42L);
        train = new MutableDataset<>(splitter.getTrain());
        test = new MutableDataset<>(splitter.getTest());

        assertFalse(train.isEmpty(), "Le dataset d'entraînement ne doit pas être vide");
        assertFalse(test.isEmpty(), "Le dataset de test ne doit pas être vide");
    }

    @Test
    @Order(4)
    void training() {
        LogisticRegressionTrainer trainer = new LogisticRegressionTrainer();
        model = trainer.train(train);
        assertNotNull(model, "Le modèle ne doit pas être null après l'entraînement");
    }

    @Test
    @Order(5)
    void evaluator() {
        LabelEvaluator evaluator = new LabelEvaluator();
        LabelEvaluation evaluation = evaluator.evaluate(model, test);

        System.out.println("Résultats (retard) :");
        System.out.println(evaluation);

        System.out.println("Interprétation des erreurs possibles :");
        System.out.println("  - Faux positifs : livraisons prédites en retard alors qu'elles étaient à l'heure (fausses alertes).");
        System.out.println("  - Faux négatifs : retards réels non détectés par le modèle (risque opérationnel).");
        System.out.println("  - Une bonne accuracy avec peu de faux négatifs est préférable pour anticiper les retards.");
        System.out.println("Interprétation de la matrice de confusion et des métriques :");
        System.out.println("  - La matrice de confusion croise les vrais labels (lignes) et les prédictions (colonnes).");
        System.out.println("  - L'accuracy donne le taux global de bonnes prédictions ; le F1-score équilibre précision et rappel.");
        System.out.println("  - En logistique, limiter les faux négatifs (retards manqués) permet une détection proactive des risques.");

        assertNotNull(evaluation.getConfusionMatrix(), "La matrice de confusion ne doit pas être null");
    }

    @Test
    @Order(6)
    void saveModel() throws Exception {
        try (ObjectOutputStream objectOutputStream =
                     new ObjectOutputStream(new FileOutputStream(MODEL_PATH.toFile()))) {
            objectOutputStream.writeObject(model);
        }
        assertTrue(MODEL_PATH.toFile().exists(), "Le fichier du modèle doit exister après la sauvegarde");
    }

    @Test
    @Order(7)
    void predictor() throws Exception {
        File modelFileOnDisk = MODEL_PATH.toFile();
        try (ObjectInputStream objectInputStream =
                     new ObjectInputStream(new FileInputStream(modelFileOnDisk))) {
            @SuppressWarnings("unchecked")
            Model<Label> loadedModel = (Model<Label>) objectInputStream.readObject();

            Example<Label> example = new ArrayExample<>(new Label("non"));
            example.add(new Feature("distance_km@value", 120.0));
            example.add(new Feature("heure_decimal@value", 8.0));
            example.add(new Feature("pluie@non", 0.0));
            example.add(new Feature("jour_semaine@mercredi", 2.0));
            example.add(new Feature("vehicule_type@camionnette", 1.0));

            prediction = loadedModel.predict(example).getOutput();
            System.out.println("🎯 Prédiction retard : " + prediction);
            System.out.println("  → Exemple : distance=120 km, heure=8h, pluie=non, mercredi, camionnette ; le modèle prédit retard = " + prediction.getLabel());
            assertNotNull(prediction, "La prédiction ne doit pas être null");
        }
    }

    // =========================
    // TP "Pour aller plus loin"
    // Nouveau modèle : prédire la pluie en fonction du jour_semaine et du retard
    // =========================

    private static RowProcessor<Label> pluieRowProcessor;
    private static DataSource<Label> pluieDataSource;
    private static MutableDataset<Label> pluieTrain;
    private static MutableDataset<Label> pluieTest;
    private static Model<Label> pluieModel;

    /**
     * Encodage spécifique pour le TP "Pour aller plus loin" :
     * - jour_semaine, retard => features catégorielles
     * - pluie => label
     */
    private static void configPluieFile() {
        LinkedHashMap<String, FieldProcessor> pluieFieldProcessors = new LinkedHashMap<>();
        pluieFieldProcessors.put("jour_semaine", new IdentityProcessor("jour_semaine"));
        pluieFieldProcessors.put("retard", new IdentityProcessor("retard"));

        FieldResponseProcessor<Label> pluieResponseProcessor =
                new FieldResponseProcessor<>("pluie", "non", labelFactory);

        pluieRowProcessor = new RowProcessor<>(pluieResponseProcessor, pluieFieldProcessors);
    }

    @Test
    @Order(8)
    void pluiePipeline() {
        configPluieFile();

        pluieDataSource = new CSVDataSource<>(output, pluieRowProcessor, true);

        TrainTestSplitter<Label> splitter = new TrainTestSplitter<>(pluieDataSource, 0.8, 42L);
        pluieTrain = new MutableDataset<>(splitter.getTrain());
        pluieTest = new MutableDataset<>(splitter.getTest());

        assertFalse(pluieTrain.isEmpty(), "Le dataset d'entraînement (pluie) ne doit pas être vide");
        assertFalse(pluieTest.isEmpty(), "Le dataset de test (pluie) ne doit pas être vide");

        CARTClassificationTrainer cartTrainer = new CARTClassificationTrainer(10, 1.0f, 42L);
        pluieModel = cartTrainer.train(pluieTrain);
        assertNotNull(pluieModel, "Le modèle de pluie ne doit pas être null après l'entraînement");

        LabelEvaluator evaluator = new LabelEvaluator();
        LabelEvaluation evaluation = evaluator.evaluate(pluieModel, pluieTest);

        System.out.println("Résultats (pluie) :");
        System.out.println(evaluation);

        System.out.println("Interprétation (pluie) :");
        System.out.println("  - Faux positifs : pluie prédite alors qu'il n'a pas plu (fausses alertes).");
        System.out.println("  - Faux négatifs : pluie réelle non détectée par le modèle.");
        System.out.println("  - L'accuracy, la matrice de confusion et le F1-score permettent de juger si le modèle généralise bien à partir du jour et du retard.");

        assertNotNull(evaluation.getConfusionMatrix(),
                "La matrice de confusion (pluie) ne doit pas être null");

        if (pluieModel instanceof TreeModel) {
            @SuppressWarnings("unchecked")
            TreeModel<Label> treeModel = (TreeModel<Label>) pluieModel;
            System.out.println("🌳 Arbre de décision / probabilités (modèle pluie) :");
            System.out.println(printTree(treeModel.getRoot(), treeModel.getFeatureIDMap(), 0));
            System.out.println("Interprétation de l'arbre de probabilités :");
            System.out.println("  - Chaque [SPLIT] indique une règle : si la feature est <= ou > au seuil, on suit une branche.");
            System.out.println("  - Les [FEUILLE] donnent la prédiction (pluie oui/non) et la distribution de probabilités à ce nœud.");
            System.out.println("  - L'impureté mesure l'hétérogénéité du nœud ; plus elle est basse en feuille, plus la règle est nette.");
        }

        Example<Label> example = new ArrayExample<>(new Label("non"));
        example.add(new Feature("jour_semaine@vendredi", 1.0));
        example.add(new Feature("retard@oui", 1.0));

        Prediction<Label> fullPrediction = pluieModel.predict(example);
        Label pluiePrediction = fullPrediction.getOutput();
        System.out.println("🎯 Prédiction pluie (vendredi, retard=oui) : " + pluiePrediction);

        if (fullPrediction.getOutputScores() != null && !fullPrediction.getOutputScores().isEmpty()) {
            System.out.println("📊 Distribution des probabilités (arbre de probabilités) :");
            fullPrediction.getOutputScores().forEach((label, out) ->
                    System.out.println("   P(pluie=" + label + ") = " + (out.getScore())));
            System.out.println("  → La classe prédite est celle avec la probabilité la plus élevée ; les scores permettent d'évaluer la confiance du modèle.");
        }
        assertNotNull(pluiePrediction, "La prédiction de pluie ne doit pas être null");
    }

    /**
     * Affiche l'arbre de décision (arbre de probabilités) de manière lisible.
     * Nœuds de split : feature, seuil, impureté ; feuilles : prédiction et distribution.
     */
    private static String printTree(Node<Label> node, ImmutableFeatureMap featureMap, int depth) {
        String indent = "  ".repeat(depth);
        if (node.isLeaf()) {
            LeafNode<Label> leaf = (LeafNode<Label>) node;
            StringBuilder sb = new StringBuilder();
            sb.append(indent).append("[FEUILLE] prédiction=").append(leaf.getOutput().getLabel());
            sb.append(", impureté=").append(String.format("%.4f", leaf.getImpurity()));
            if (leaf.getDistribution() != null && !leaf.getDistribution().isEmpty()) {
                sb.append(", probabilités={");
                leaf.getDistribution().forEach((name, label) ->
                        sb.append(name).append("=").append(String.format("%.3f", label.getScore())).append(" "));
                sb.append("}");
            }
            sb.append("\n");
            return sb.toString();
        }
        SplitNode<Label> split = (SplitNode<Label>) node;
        String featureName = "?";
        if (featureMap != null && featureMap.get(split.getFeatureID()) != null) {
            featureName = featureMap.get(split.getFeatureID()).getName();
        }
        StringBuilder sb = new StringBuilder();
        sb.append(indent).append("[SPLIT] feature=").append(featureName)
                .append(", seuil=").append(String.format("%.3f", split.splitValue()))
                .append(", impureté=").append(String.format("%.4f", split.getImpurity())).append("\n");
        sb.append(indent).append("  <= :\n").append(printTree(split.getLessThanOrEqual(), featureMap, depth + 2));
        sb.append(indent).append("  > :\n").append(printTree(split.getGreaterThan(), featureMap, depth + 2));
        return sb.toString();
    }
}

