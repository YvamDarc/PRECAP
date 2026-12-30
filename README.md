# Precap V2 — validation explicite

Décompresser les fichiers ensemble à la racine du dépôt. Streamlit Cloud : Python 3.12, app.py. En local : pip install -r requirements.txt puis streamlit run app.py. Pour les tests : installer pytest et lancer python -m pytest -q.

Dans Settings → Secrets, conserver APP_PASSWORD et ajouter ADMIN_CODE, chacun sous forme de chaîne entre guillemets. Choisir deux valeurs longues et différentes. Aucun vrai code dans GitHub. Si ADMIN_CODE est absent ou identique au mot de passe, le bouton est masqué. Token Pennylane saisi durant la session, lecture des comptes, journaux et écritures. En mode portable, exporter régulièrement le projet ; pour Supabase utiliser le SQL et les paramètres d’exemple, avec un projet distinct par dossier.

## Test guidé
1. Ouvrir Admin dans la barre latérale avant de charger la démonstration. La capture commence à l’activation. Les opérations antérieures ne sont pas reconstituées.
2. Données & comptes → Démonstration. Contrôler le passage des ventes 707100 aux jours complets : le dimanche sans vente doit être à zéro.
3. Variables : sélectionner un retard J−7. Entraînement → Comprendre les réglages : illustrations simulées. Cocher la progression pour voir les arbres réels par groupes. Le moteur produit un modèle uniquement après clic sur Entraîner.
4. Validation : une configuration manuelle par défaut, ou cocher « Étudier l’influence d’un hyperparamètre » et saisir par exemple max_depth = 2;3;4. Tous les autres réglages restent fixes. La courbe affiche la métrique, son unité et le minimum. Le bouton « Appliquer ces réglages à Entraînement » transfère explicitement les réglages, sans écraser un modèle existant ; relancer Entraînement pour créer une nouvelle version et associer les bandes si la base correspond. La réserve finale ne doit jamais guider le choix des paramètres.
5. Prévisions : créer une période après la fin d’entraînement. Tester les contributions et le chemin d’un arbre. Actualisation Pennylane sur modèle lié : relit les mouvements de la période, applique les règles archivées et remplace les réels des dates demandées. Vérifier le total sur une courte période avant usage.
6. Modifier le bornage ou la source. Vérifier l’avertissement de base différente et l’immutabilité des anciens CSV.

## Contrôle
Le bouton en bas des pages ou dans la barre latérale ouvre les étapes, la plus récente en premier. Les transformations métier sont instrumentées, pas chaque variable temporaire Python. Les prévisualisations recalculées peuvent aussi apparaître. Les dates et y sont ajoutés pour repérage aux entrées d’apprentissage ; seules les variables explicatives entrent dans X. Les données de prévision incluent les jours intermédiaires nécessaires aux retards. Les empreintes de CSV identifient le contenu ; la référence de base inclut aussi le périmètre, la source et les variables.

CSV UTF-8 BOM, séparateur point-virgule, point décimal, valeurs absentes <NA>. Importer en texte pour préserver les identifiants. Le ZIP contient journal.json et les CSV dédupliqués par empreinte SHA-256 : avant.sha256 et apres.sha256 donnent les noms des deux fichiers, avec suffixe .csv. Les fichiers contiennent des données du dossier, à garder confidentiels. Le code administrateur protège les contrôles supplémentaires, pas les exports métier ordinaires.

Journal en mémoire de session : verrouiller et effacer après usage. Expiration contrôlée à la prochaine interaction après 1 h ; restauration de projet ou fin de session : journal perdu. Au-delà de 64 Mio compressés ou 5 000 étapes, exporter et réactiver. Le mode audit ajoute un coût de calcul ; commencer avec un petit nombre de simulations. Aucune sauvegarde du journal dans les projets.


## Métriques de validation V2

MAE et RMSE sont exprimées en euros. MAPE et MdAPE sont la moyenne/médiane de 100 × |réel − prévu| / |réel| sur les observations dont le réel est non nul. Les lignes exclues ne sont pas assimilées à zéro erreur ; les effectifs utilisés sont affichés, et le score est indéfini si aucun réel non nul n’existe. sMAPE est la moyenne de 200 × |réel − prévu| / (|réel| + |prévu|), avec contribution 0 si les deux sont nuls. WAPE et biais restent des indicateurs de diagnostic. Les trois lectures restent disponibles, y compris les périodes partielles signalées dans le détail. Les valeurs sont comparables uniquement à protocole, lecture et métrique identiques.

La recherche aléatoire d’hyperparamètres est supprimée ; les graines fixes du moteur XGBoost sont conservées. Pour préserver l’indépendance du test final, ne pas réutiliser ses résultats lors des ajustements. Les anciens projets restent au format 1. Pour essayer V2 sur Streamlit Cloud, sélectionner la branche v2, app.py, et utiliser un PROJECT_ID de test distinct si Supabase est activé.
