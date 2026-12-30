import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest


def test_complete_demo_journey():
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    assert not at.exception
    next(r for r in at.radio if r.label=='Source').set_value('Démonstration').run()
    next(b for b in at.button if b.label=='Charger la démonstration').click().run()
    assert not at.exception
    assert not at.error, [x.value for x in at.error]
    assert len(at.session_state.project['daily'])>1300
    at.sidebar.radio[0].set_value('Variables').run()
    assert not at.exception
    next(b for b in at.button if b.label=='Enregistrer les variables').click().run()
    assert at.sidebar.radio[0].options.index('Validation') < at.sidebar.radio[0].options.index('Entraînement')
    at.sidebar.radio[0].set_value('Entraînement').run()
    next(n for n in at.number_input if n.label=='n_estimators').set_value(12)
    next(b for b in at.button if b.label=='Entraîner le modèle').click().run()
    assert not at.error and not at.exception
    original_model=at.session_state.project['active_model']
    at.sidebar.radio[0].set_value('Validation').run()
    assert not any(n.label=='Nombre de configurations à tester' for n in at.number_input)
    assert not any(n.label=='N jours par bloc' for n in at.number_input)
    next(n for n in at.number_input if n.label=='n_estimators').set_value(10)
    next(b for b in at.button if b.label=='Lancer la validation croisée').click().run(timeout=120)
    assert not at.exception
    assert not at.error, [x.value for x in at.error]
    assert list(at.session_state.project['models'])==[original_model]
    assert len(at.session_state.project['evaluations']['pending']['trials'])==1
    assert at.session_state.project['params']['n_estimators']==12
    next(b for b in at.button if b.label=='Appliquer ces réglages à Entraînement').click().run()
    assert at.session_state.project['params']['n_estimators']==10
    at.sidebar.radio[0].set_value('Entraînement').run()
    next(b for b in at.button if b.label=='Entraîner le modèle').click().run()
    assert len(at.session_state.project['models'])==2
    assert original_model in at.session_state.project['models']
    at.sidebar.radio[0].set_value('Prévisions').run()
    next(b for b in at.button if b.label=='Créer et conserver cette prévision').click().run()
    assert not at.exception
    assert not at.error,[x.value for x in at.error]
    assert len(at.session_state.project['runs'])==1
    next(b for b in at.button if b.label=='Expliquer cette journée').click().run()
    assert not at.error and not at.exception
    next(b for b in at.button if b.label=='Suivre la décision').click().run()
    assert not at.error and not at.exception
    original=at.session_state.project['runs'][0]['predictions']
    at.sidebar.radio[0].set_value('Écarts & questionnaire').run()
    next(b for b in at.button if b.label=='Analyser cette date').click().run()
    next(t for t in at.text_area if t.label=='Explication / constat').set_value('Test de suivi')
    next(b for b in at.button if b.label=='Enregistrer la fiche').click().run()
    assert not at.exception
    assert not at.error,[x.value for x in at.error]
    assert len(at.session_state.project['notes'])==1
    assert at.session_state.project['runs'][0]['predictions']==original
    at.sidebar.radio[0].set_value('Projet & sauvegardes').run()
    assert not at.exception
    assert not at.error,[x.value for x in at.error]


def test_password_gate():
    at=AppTest.from_file(str(ROOT/'app.py'))
    at.secrets['APP_PASSWORD']='correct-password'
    at.run()
    assert len(at.sidebar.radio)==0
    at.text_input[0].set_value('wrong')
    at.button[0].click().run()
    assert at.error
    at.text_input[0].set_value('correct-password')
    at.button[0].click().run()
    assert not at.exception
    assert len(at.sidebar.radio)==1


def test_validation_curve_explicit_only():
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    next(r for r in at.radio if r.label=='Source').set_value('Démonstration').run()
    next(b for b in at.button if b.label=='Charger la démonstration').click().run()
    at.sidebar.radio[0].set_value('Validation').run()
    reading=next(r for r in at.radio if r.label=='Quelle erreur minimiser ?')
    assert reading.options==['Erreur journalière','Total de période','Cumul progressif']
    reading.set_value('Total de période').run()
    next(s for s in at.selectbox if s.label=='Période des cumuls').set_value('Blocs de N jours').run()
    assert any(n.label=='N jours par bloc' for n in at.number_input)
    next(c for c in at.checkbox if 'influence' in c.label).check().run()
    next(t for t in at.text_input if 'Valeurs pour la courbe' in t.label).set_value('2;4;6')
    next(s for s in at.selectbox if s.label=='Critère à minimiser').set_value('sMAPE')
    next(b for b in at.button if b.label=='Lancer la validation croisée').click().run(timeout=120)
    assert not at.error and not at.exception, [x.value for x in at.error]
    ev=at.session_state.project['evaluations']['pending']
    assert ev['bundle']['protocol']['objective']=='Total de période'
    for mode in ('Validation de sélection','Test final indépendant'):
        next(r for r in at.radio if r.label=='Résultats à afficher').set_value(mode).run()
        assert any('Erreur absolue moyenne par jour' in m.label for m in at.metric)
        assert any('Erreur absolue (€)' in d.value.columns for d in at.dataframe)
    assert [t['n_estimators'] for t in ev['trials']]==[2,4,6]
    assert at.session_state.project['params']['n_estimators']==180
    assert ev['bundle']['params']['n_estimators'] in (2,4,6)
    next(b for b in at.button if b.label=='Appliquer ces réglages à Entraînement').click().run()
    assert at.session_state.project['params']==ev['bundle']['params']


def test_forecast_uses_production_fit_after_validation():
    import numpy as np
    from data import frame
    from modeling import fit_model, forecast

    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
    def click(label):
        next(b for b in at.button if b.label==label).click().run()
        assert not at.error and not at.exception, [e.value for e in at.error]

    next(r for r in at.radio if r.label=='Source').set_value('Démonstration').run()
    click('Charger la démonstration')
    nav=lambda page: at.sidebar.radio[0].set_value(page).run()
    def validate(n):
        nav('Validation')
        next(w for w in at.number_input if w.label=='n_estimators').set_value(n)
        click('Lancer la validation croisée')
        click('Appliquer ces réglages à Entraînement')

    validate(15)
    project=at.session_state.project
    assert not project['models']
    assert 'model' not in project['evaluations']['pending']['bundle']
    nav('Prévisions')
    assert not any('Créer et conserver' in b.label for b in at.button)
    nav('Entraînement')
    click('Entraîner le modèle')
    production_id=project['active_model']
    model=project['models'][production_id]
    assert model['params']['n_estimators']==15 and 'bands' in model
    daily=frame(project['daily'])
    assert len(model['history'])==len(daily)
    assert model['train_end']==str(daily.date.max().date())
    def predict():
        nav('Prévisions')
        click('Créer et conserver cette prévision')
        run=project['runs'][-1]
        assert run['model_id']==production_id and run['origin']==model['train_end']
        return frame(run['inputs']),frame(run['predictions']).pred.to_numpy()

    future,first=predict()
    assert future.date.min()>daily.date.max()
    ref=fit_model(daily,project['features'],model['params'],[])
    np.testing.assert_allclose(first,forecast(ref,future),rtol=1e-8)
    reserve=model['protocol']['holdout']
    partial=fit_model(daily.iloc[:-reserve],project['features'],model['params'],[])
    assert not np.allclose(first,forecast(partial,future))
    validate(3)
    assert project['params']['n_estimators']==3
    assert project['active_model']==production_id
    _,second=predict()
    np.testing.assert_array_equal(first,second)
