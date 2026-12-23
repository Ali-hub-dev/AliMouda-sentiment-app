# Fiche de cadrage : Priorisation des avis négatifs

> Remplir chaque rubrique en une à trois phrases. Les rubriques marquées (obligatoire) sont vérifiées par `pytest`.

## Besoin en une phrase (obligatoire)

Repérer les avis clients négatifs dès leur arrivée pour les placer en tête de la file de traitement.

## Utilisateur final (obligatoire)

Les agents de la relation client, qui traitent aujourd'hui les avis dans leur ordre d'arrivée.

## Approche retenue (obligatoire)

Cocher une seule case :

- [ ] Règles métier
- [x] Machine learning
- [ ] RAG
- [ ] Modèle génératif seul

## Justification (obligatoire, citer au moins deux critères de la grille : (a) données étiquetées, (b) vérifiabilité, (c) coût par requête, (d) conséquence d'une erreur)

(a) Des avis étiquetés existent à faible coût, car la note en étoiles laissée par le client sert d'étiquette. (c) Avec des milliers d'avis par jour, un classifieur local coûte presque rien par requête, contrairement à un appel à un modèle de langage. (d) Une erreur est peu grave et réversible : l'avis est traité plus tard, mais il n'est pas perdu.

## Données nécessaires et leur origine (obligatoire)

Des avis en français avec leur note : le jeu public Allociné pour l'entraînement, et un petit jeu fictif d'avis de commerce en ligne pour les démonstrations. Les avis à note moyenne sont examinés à part, car leur étiquette est ambiguë.

## Métrique de succès et seuil d'acceptation (obligatoire)

F1 macro d'au moins 0,85 sur un jeu de test tenu à l'écart de l'entraînement, avec un rappel d'au moins 0,90 sur la classe négative.

## Conséquence d'une erreur et validation humaine prévue (obligatoire)

Un avis négatif manqué retarde la réponse à un client mécontent ; un avis positif mal classé fait perdre quelques secondes à un agent. Les avis dont la confiance est faible sont relus par un agent, qui peut corriger le classement avant toute réponse.

## Risques éthiques ou de confidentialité (obligatoire)

Un avis peut contenir un nom, un numéro de commande ou une adresse : anonymisation avant stockage et modèle hébergé en interne. Il faut aussi vérifier que les avis mal orthographiés ne sont pas moins bien classés que les autres.

## Approche écartée et pourquoi (facultatif)

Règles par mots-clés : elles échouent sur la négation (« pas mal »), l'ironie et les avis mitigés.
