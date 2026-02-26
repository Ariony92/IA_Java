package tp_avancee_dev;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;

/**
 * Prétraitement du fichier CSV :
 * - lit le CSV d'entrée
 * - convertit la colonne heure_depart au format décimal (heure_decimal)
 * - écrit un nouveau CSV avec une colonne supplémentaire heure_decimal.
 */
public final class HeureDepartPreprocessor {

    private static final DateTimeFormatter TIME_FORMATTER = DateTimeFormatter.ofPattern("H:mm");

    private HeureDepartPreprocessor() {
    }

    /**
     * Convertit le fichier CSV d'entrée en ajoutant une colonne heure_decimal.
     *
     * @param input  
     * @param output
     */
    public static void convertPreprocessor(Path input, Path output) {
        try (BufferedReader reader = Files.newBufferedReader(input);
             BufferedWriter writer = Files.newBufferedWriter(output)) {

            String header = reader.readLine();
            if (header == null) {
                throw new IllegalArgumentException("Le fichier CSV d'entrée est vide");
            }

            writer.write(header + ",heure_decimal");
            writer.newLine();

            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                String[] parts = line.split(",");
                if (parts.length < 7) {
                    continue;
                }
                String heureDepart = parts[1];
                double heureDecimal = parseHeureToDecimal(heureDepart);
                writer.write(line + "," + heureDecimal);
                writer.newLine();
            }
        } catch (IOException e) {
            throw new UncheckedIOException("Erreur lors de la conversion du fichier CSV", e);
        }
    }

    private static double parseHeureToDecimal(String heure) {
        LocalTime time = LocalTime.parse(heure, TIME_FORMATTER);
        return time.getHour() + time.getMinute() / 60.0;
    }
}

