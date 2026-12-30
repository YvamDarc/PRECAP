# Precap — version de test

Décompresser les fichiers ensemble à la racine du dépôt. Streamlit Cloud : Python 3.12, app.py. En local : pip install -r requirements.txt puis streamlit run app.py. Pour les tests : installer pytest et lancer python -m pytest -q.

Dans Settings → Secrets, conserver APP_PASSWORD et ajouter ADMIN_CODE, chacun sous forme de chaîne entre guillemets. Choisir deux valeurs longues et différentes. Aucun vrai code dans GitHub. Si ADMIN_CODE est absent ou identique au mot de passe, le bouton est masqué. Token Pennylane saisi durant la session, lecture des comptes, journaux et écritures. En mode portable, exporter régulièrement le projet ; pour Supabase utiliser le SQL et les paramètres d’exemple, avec un projet distinct par dossier.

## Test guidé
1. Ouvrir Admin dans la barre latérale avant de charger la démonstration. La capture commence à l’activation. Les opérations antérieures ne sont pas reconstituées.
2. Données & comptes → Démonstration. Contrôler le passage des ventes 707100 aux jours complets : le dimanche sans vente doit être à zéro.
3. Variables : sélectionner un retard J−7. Dans Validation, tester max_depth avec 2;3;4. Examiner les découpages, l’origine, l’encodage et les résultats de chaque simulation. Le score le plus bas gagne. La réserve finale ne doit pas servir à régler les paramètres.
4. Entraînement → Comprendre les réglages : illustrations simulées. Cocher la progression pour voir les arbres réels par groupes. Sur un petit jeu, cela peut être quasi instantané. Le moteur produit un modèle uniquement après clic sur Entraîner. Les bandes nécessitent une validation correspondante.
5. Prévisions : créer une période après la fin d’entraînement. Tester les contributions et le chemin d’un arbre. Actualisation Pennylane sur modèle lié : relit les mouvements de la période, applique les règles archivées et remplace les réels des dates demandées. Vérifier le total sur une courte période avant usage.
6. Modifier le bornage ou la source. Vérifier l’avertissement de base différente et l’immutabilité des anciens CSV.

## Contrôle
Le bouton en bas des pages ou dans la barre latérale ouvre les étapes, la plus récente en premier. Les transformations métier sont instrumentées, pas chaque variable temporaire Python. Les prévisualisations recalculées peuvent aussi apparaître. Les dates et y sont ajoutés pour repérage aux entrées d’apprentissage ; seules les variables explicatives entrent dans X. Les données de prévision incluent les jours intermédiaires nécessaires aux retards. Les empreintes de CSV identifient le contenu ; la référence de base inclut aussi le périmètre, la source et les variables.

CSV UTF-8 BOM, séparateur point-virgule, point décimal, valeurs absentes <NA>. Importer en texte pour préserver les identifiants. Le ZIP contient journal.json et les CSV dédupliqués par empreinte SHA-256 : avant.sha256 et apres.sha256 donnent les noms des deux fichiers, avec suffixe .csv. Les fichiers contiennent des données du dossier, à garder confidentiels. Le code administrateur protège les contrôles supplémentaires, pas les exports métier ordinaires.

Journal en mémoire de session : verrouiller et effacer après usage. Expiration contrôlée à la prochaine interaction après 1 h ; restauration de projet ou fin de session : journal perdu. Au-delà de 64 Mio compressés ou 5 000 étapes, exporter et réactiver. Le mode audit ajoute un coût de calcul ; commencer avec un petit nombre de simulations. Aucune sauvegarde du journal dans les projets.
