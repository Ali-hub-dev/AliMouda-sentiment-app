# Fiche de cadrage : Ordonnances incomplètes en pharmacie

> Remplir chaque rubrique en une à trois phrases. Les rubriques marquées (obligatoire) sont vérifiées par `pytest`.

## Besoin en une phrase (obligatoire)

Signaler au pharmacien, avant la délivrance, toute ordonnance à laquelle il manque une mention obligatoire (prescripteur, date, patient, médicament, dosage, posologie, durée, signature).

## Utilisateur final (obligatoire)

Le pharmacien et les préparateurs au comptoir, qui voient la liste des champs manquants au moment de saisir l'ordonnance.

## Approche retenue (obligatoire)

Cocher une seule case :

- [x] Règles métier
- [ ] Machine learning
- [ ] RAG
- [ ] Modèle génératif seul

## Justification (obligatoire, citer au moins deux critères de la grille : (a) données étiquetées, (b) vérifiabilité, (c) coût par requête, (d) conséquence d'une erreur)

(b) La liste des mentions obligatoires est connue et stable : chaque alerte doit désigner la règle non respectée, ce qu'une règle explicite garantit. (d) Une ordonnance incomplète acceptée à tort peut entraîner une erreur de dosage : un résultat seulement probable ne suffit pas. (a) Aucun jeu d'ordonnances étiquetées n'est disponible, et il n'est pas nécessaire puisque la logique est déjà connue.

## Données nécessaires et leur origine (obligatoire)

Les champs structurés saisis au comptoir et la liste des mentions obligatoires validée par le pharmacien responsable. Pour les tests, des ordonnances entièrement fictives, complètes et incomplètes.

## Métrique de succès et seuil d'acceptation (obligatoire)

Rappel de 1,00 sur les ordonnances incomplètes d'un jeu de test de 200 ordonnances fictives, avec au plus 5 % de fausses alertes sur les ordonnances complètes.

## Conséquence d'une erreur et validation humaine prévue (obligatoire)

Une ordonnance incomplète non signalée met le patient en danger ; une fausse alerte fait perdre une minute. Le système ne bloque ni ne valide rien seul : le pharmacien relit chaque ordonnance et décide avant la délivrance.

## Risques éthiques ou de confidentialité (obligatoire)

Les ordonnances sont des données de santé (RGPD, loi 09-08) : traitement local, accès réservé au personnel autorisé, aucun nom de patient dans les journaux, aucune donnée réelle dans ce cours.

## Approche écartée et pourquoi (facultatif)

Machine learning : il faudrait étiqueter des données de santé pour réapprendre des règles déjà écrites, avec un taux d'erreur en plus.
