from datetime import date,timedelta
from copy import deepcopy
import hashlib
import hmac
import json
import uuid
import audit
from pathlib import Path
from pedagogy import explain,Progress
from modeling import fit_model, daily_errors
LOGO=str(Path(__file__).with_name('precap.png'))
import pandas as pd
import numpy as np
import streamlit as st
from data import Pennylane,select_lines,aggregate,records,frame,demo,merge_external,read_table,dates,number
from modeling import CALENDAR,DEFAULT_PARAMS,history_depth,train_pipeline,forecast,score_tables,summaries,stamp
from storage import new_project,dump_project,load_project,CloudStore
from ui_helpers import import_external,excel_bytes,chart,validation_chart

st.set_page_config(page_title='Precap V2 · Prévisions',page_icon=LOGO,layout='wide')


def secret(key,default=''):
    try: return st.secrets.get(key,default)
    except FileNotFoundError: return default


def target_signature(p):
    return hashlib.sha256(json.dumps(p['account_config'],sort_keys=True).encode()).hexdigest()


def authenticate():
    password=secret('APP_PASSWORD')
    live=bool(secret('PENNYLANE_TOKEN') or secret('SUPABASE_SECRET_KEY') or secret('SUPABASE_SERVICE_ROLE_KEY'))
    if live and not password:
        st.error('Ajouter APP_PASSWORD dans les secrets pour protéger les données du dossier.'); st.stop()
    if password and not st.session_state.get('authenticated'):
        st.image(LOGO,width=100); st.title('Precap')
        with st.form('login'):
            entered=st.text_input('Mot de passe',type='password')
            go=st.form_submit_button('Ouvrir le dossier')
        if go:
            if hmac.compare_digest(entered.encode(),str(password).encode()):
                st.session_state.authenticated=True; st.rerun()
            st.error('Mot de passe incorrect.')
        st.stop()


def cloud():
    url,key=secret('SUPABASE_URL'),secret('SUPABASE_SECRET_KEY') or secret('SUPABASE_SERVICE_ROLE_KEY')
    if url and key: return CloudStore(url,key,str(secret('PROJECT_ID','mon-dossier')))
    return None


def changed(message='Modifications conservées dans la session.'):
    st.session_state.dirty=True
    backend=cloud()
    if backend and not st.session_state.get('cloud_blocked'):
        try:
            st.session_state.cloud_version=backend.save(P,st.session_state.get('cloud_version'))
            st.session_state.dirty=False
            st.success(message+' Sauvegarde distante effectuée.')
        except ValueError as e:
            st.session_state.cloud_blocked=True
            st.error(str(e))
    else: st.success(message)


def need_daily():
    if not P['daily']:
        st.info('Commencer par la page Données & comptes.'); st.stop()
    return frame(P['daily'])


def connection(key):
    if not secret('APP_PASSWORD'):
        st.info('Configurer APP_PASSWORD pour accéder à Pennylane.');return None
    token=st.text_input('Token Pennylane',type='password',value=st.session_state.get('pl_session',''),key=key)
    st.session_state.pl_session=token
    return Pennylane(token.strip(),secret('PENNYLANE_COMPANY_ID')) if token.strip() else None


def source_page():
    st.title('Données & comptes')
    st.write('Crédits − débits, cumulés par jour. Chaque journée absente vaut zéro sur toute la période récupérée.')
    source_mode=st.radio('Source',['Pennylane','Import comptable CSV / Excel','Démonstration'],horizontal=True)
    src=P['source']
    c1,c2=st.columns(2)
    begin=c1.date_input('Début de récupération',value=pd.Timestamp(src.get('start','2023-01-01')).date())
    end=c2.date_input('Comptabilité complète jusqu’au',value=pd.Timestamp(src.get('end',date.today()-timedelta(days=1))).date())
    if source_mode=='Pennylane':
        client=connection('pl_source')
        if st.button('Synchroniser Pennylane',type='primary',disabled=not client):
            if begin>end: raise ValueError('Dates inversées.')
            status=st.empty()
            with st.spinner('Récupération complète de la période…'):
                lines=client.snapshot(begin,end,lambda n:status.caption(f'{n:,} lignes reçues'))
            install_lines(lines,'Pennylane',begin,end)
    elif source_mode=='Démonstration':
        st.info('Données fictives du 01/01/2023 au 30/09/2026. Aucun appel Pennylane.')
        if st.button('Charger la démonstration',type='primary'):
            install_lines(demo(),'Démonstration',date(2023,1,1),date(2026,9,30)); st.rerun()
    else:
        f=st.file_uploader('Grand livre / FEC / export de mouvements',type=['csv','txt','xlsx','xlsm'])
        if f:
            sheet=0
            if f.name.lower().endswith(('.xlsx','.xlsm')):
                from io import BytesIO
                sheet=st.selectbox('Onglet comptable',pd.ExcelFile(BytesIO(f.getvalue())).sheet_names)
            df=read_table(f.getvalue(),f.name,sheet)
            st.dataframe(df.head(),hide_index=True)
            mapping={}
            aliases={'date':['EcritureDate','Date','date'],'account':['CompteNum','Compte','account'],'account_label':['CompteLib','Libellé compte','account_label'],'journal':['JournalCode','Journal','journal'],'debit':['Debit','Débit','debit'],'credit':['Credit','Crédit','credit']}
            for field,possible in aliases.items():
                options=list(df.columns)
                default=next((x for x in possible if x in options),options[0])
                mapping[field]=st.selectbox(field,options,index=options.index(default),key='map_'+field)
            if st.button('Charger cet export',type='primary'):
                lines=pd.DataFrame({k:df[v].to_numpy() for k,v in mapping.items()})
                lines['date']=dates(lines.date).to_numpy()
                for c in ['debit','credit']: lines[c]=number(lines[c].fillna(0))
                for c in ['account','journal','account_label']: lines[c]=lines[c].fillna('').astype(str).str.strip()
                lines['account']=lines['account'].str.replace(r'^(\d+)\.0$',r'\1',regex=True)
                lines['id']=[str(i) for i in range(len(lines))]; lines['label']='Import'
                audit.trace('Import et correspondance des colonnes',df,lines,fichier=f.name,onglet=sheet,mapping=mapping)
                install_lines(lines,'Import '+f.name,begin,end)
    if not P['lines']:
        st.info('Aucun mouvement chargé.'); return
    st.divider()
    st.caption(f"Source : {P['source'].get('mode')} · période {P['source'].get('start')} → {P['source'].get('end')} · synchronisation {P['source'].get('synced_at','')}")
    lines=frame(P['lines']); cfg=P['account_config']
    with st.form('accounts'):
        left,right=st.columns(2)
        prefixes=left.text_input('Préfixes inclus (ex. 706;707)',value=cfg['prefixes'])
        exact=right.text_input('Comptes exacts supplémentaires',value=cfg['exact'])
        ranges=left.text_input('Plages inclusives (ex. 706000:707999)',value=cfg['ranges'],help='Comparaison textuelle. Utiliser des bornes de même longueur que vos comptes ou préférer les préfixes.')
        exclude=right.text_input('Préfixes exclus',value=cfg['exclude'])
        journals=sorted(lines.journal.astype(str).unique())
        excluded=st.multiselect('Journaux exclus',journals,default=[j for j in cfg['excluded_journals'] if j in journals])
        if st.form_submit_button('Appliquer les comptes et reconstruire le CA'):
            new_cfg=dict(prefixes=prefixes,exact=exact,ranges=ranges,exclude=exclude,excluded_journals=excluded)
            selected=select_lines(lines,new_cfg)
            if selected.empty: raise ValueError('Aucune ligne dans cette sélection. Les paramètres précédents sont conservés.')
            daily,control=aggregate(selected,P['source']['start'],P['source']['end'])
            P['account_config']=new_cfg; P['daily']=records(daily); P['controls']=records(control)
            changed('Sélection appliquée. Les anciens modèles restent conservés.'); st.rerun()
    if P['daily']:
        daily=frame(P['daily']); selected=select_lines(lines,P['account_config'])
        a,b,c=st.columns(3)
        a.metric('CA HT total',f'{daily.y.sum():,.2f} €'); b.metric('Jours',len(daily)); c.metric('Jours à zéro',int((daily.y==0).sum()))
        st.dataframe(selected[['account','account_label']].drop_duplicates().sort_values('account'),hide_index=True)
        st.plotly_chart(chart(daily,real='y',title='CA HT réel récupéré'),use_container_width=True)
        st.dataframe(pd.DataFrame(P['controls']),hide_index=True)
        st.download_button('Exporter les contrôles',excel_bytes({'Journalier':daily,'Comptes et mois':pd.DataFrame(P['controls'])}),'controle_ca.xlsx')


def install_lines(lines,mode,begin,end):
    if begin>end: raise ValueError('Dates inversées.')
    audit.context(source=mode,debut=str(begin),fin=str(end))
    audit.trace('Remplacement de la base',frame(P['lines']),lines)
    old=set(str(r['id']) for r in P['lines'])
    selected=select_lines(lines,P['account_config'])
    daily,control=aggregate(selected,begin,end)
    P['lines']=records(lines)
    P['source']={'mode':mode,'start':str(begin),'end':str(end),'synced_at':stamp()}
    P['daily']=records(daily); P['controls']=records(control)
    new=set(lines.id.astype(str))
    changed(f'{len(lines)} mouvements chargés ; {len(new-old)} nouveaux IDs, {len(old-new)} anciens IDs absents du nouveau périmètre.')


def variables_page():
    st.title('Variables du modèle')
    daily=need_daily()
    st.subheader('Calendrier automatique')
    cfg=P['features']
    with st.form('features'):
        preset=st.selectbox('Sélection rapide',['Personnalisée','Essentiel','Calendrier complet','Aucun calendrier'])
        chosen=st.multiselect('Variables calendaires',list(CALENDAR),default=cfg['calendar'],format_func=lambda c:CALENDAR[c])
        country=st.selectbox('Pays des jours fériés',['FR','BE','CH','LU'],index=['FR','BE','CH','LU'].index(cfg.get('country','FR')))
        subdiv=st.text_input('Subdivision éventuelle (vide = calendrier national)',value=cfg.get('subdiv') or '',help='Code reconnu par python-holidays, par exemple Alsace-Moselle selon le pays. Laisser vide pour le cas courant.')
        lags=st.multiselect('CA des jours précédents — facultatif',[1,7,14,28,364],default=cfg['lags'])
        rolling=st.multiselect('Moyennes des jours précédents — facultatif',[7,14,28],default=cfg['rolling'])
        st.caption('En prévision, les retards futurs utilisent les prévisions précédentes. Les fériés sont des indicateurs 0/1, sans fermeture imposée.')
        if st.form_submit_button('Enregistrer les variables'):
            if preset=='Essentiel': chosen=['weekday','month','day','week','holiday']
            elif preset=='Calendrier complet': chosen=list(CALENDAR)
            elif preset=='Aucun calendrier': chosen=[]
            new_cfg={'calendar':chosen,'lags':lags,'rolling':rolling,'country':country,'subdiv':subdiv or None}
            from modeling import base_features
            base_features(daily,new_cfg,[])  # Valider le calendrier avant modification.
            from modeling import base_features
            audit.trace('Choix du calendrier',daily,base_features(daily,new_cfg,[]),options=new_cfg)
            P['features']=new_cfg; changed('Variables enregistrées.'); st.rerun()
    st.subheader('Fichiers complémentaires')
    st.write('Une source peut contenir plusieurs variables. Ajouter les sources une par une ; le même nom remplace la source existante.')
    for s in P['sources']:
        with st.expander(s['name']+' · '+', '.join(s['columns'])):
            st.dataframe(frame(s['data']).head(),hide_index=True)
            if st.button('Retirer cette source',key='remove_'+s['name']):
                P['sources']=[x for x in P['sources'] if x['name']!=s['name']]; changed(); st.rerun()
    with st.expander('Ajouter / remplacer un Excel ou CSV',expanded=not P['sources']):
        new=import_external('historical')
        known=st.checkbox('Ces valeurs étaient connues à l’avance aux dates de simulation (planning, calendrier, scénario archivé…).')
        if st.button('Associer cette source',disabled=new is None):
            if not known: raise ValueError('Confirmer la disponibilité à l’avance des variables pour une validation prospective.')
            P['sources']=[s for s in P['sources'] if s['name']!=new['name']]+[new]
            changed('Source associée.'); st.rerun()
    merged=merge_external(daily,P['sources'])
    st.subheader('Jeu de données fusionné')
    st.dataframe(merged.head(100),hide_index=True)
    missing=merged.drop(columns=['date','y']).isna().sum()
    if (missing>0).any(): st.warning('Dates non couvertes dans les imports : '+str(missing[missing>0].to_dict())+'. La période d’entraînement choisie devra être entièrement couverte.')
    st.download_button('Exporter le jeu fusionné',excel_bytes({'Donnees':merged}),'donnees_fusionnees.xlsx')


def signature(df):
    return hashlib.sha256((df.to_json(date_format='iso')+json.dumps([P['features'],P['account_config'],P['source']],sort_keys=True)).encode()).hexdigest()


def train_page():
    st.title('Entraînement')
    daily=need_daily()
    settings=P['training_settings']
    a,b=st.columns(2)
    start=a.date_input('Début',pd.Timestamp(settings.get('start',daily.date.min())).date())
    end=b.date_input('Fin',pd.Timestamp(settings.get('end',daily.date.max())).date())
    params={}
    with st.expander('Réglages XGBoost'):
        for k,v in P['params'].items():
            params[k]=st.number_input(k,value=v,min_value=1 if isinstance(v,int) else .001,max_value=(16 if k=='max_depth' else 5000) if isinstance(v,int) else (100. if k=='reg_lambda' else 1.),key='prod_'+k+str(v))
    if st.button('Comprendre les réglages',type='tertiary'): explain(params)
    progress=st.checkbox('Visualiser la construction des arbres')
    merged=merge_external(daily,P['sources'])
    df=merged[merged.date.between(pd.Timestamp(start),pd.Timestamp(end))].reset_index(drop=True)
    if df.empty or df.date.min().date()!=start or df.date.max().date()!=end:
        st.info('Sélectionner des dates couvertes par la base.');return
    st.caption(f"{len(df)} jours · base {signature(df)[:12]} · {P['source']['mode']}")
    st.caption('Pour associer les scores et bandes à un modèle de production, relancer cet entraînement après la validation avec les mêmes données et réglages.')
    ev=P['evaluations'].get('pending')
    same=ev and ev['signature']==signature(df) and params==ev['bundle']['params']
    if ev and not same: st.warning('Données, période ou réglages différents de la validation. Ses scores et bandes ne seront pas associés.')
    if st.button('Entraîner le modèle',type='primary'):
        audit.context(base=signature(df),source=P['source'],operation='Production',parametres=params)
        audit.trace('Bornage de production',merged,df)
        bundle=fit_model(df,P['features'],params,[k for k in df if k not in ('date','y')],Progress(params['n_estimators']) if progress else None)
        if same:
            # La validation ne peut remplacer ni le modèle ajusté ni son historique.
            for field in ('protocol','bands','coverage_holdout'):
                if field in ev['bundle']:
                    bundle[field]=deepcopy(ev['bundle'][field])
            P['evaluations'][bundle['id']]=deepcopy(ev)
        bundle.update(target_signature=target_signature(P),account_config=deepcopy(P['account_config']),
            source_snapshot=deepcopy(P['source']),training_data=records(df),base_id=signature(df),
            anchor=P['lines'][0]['id'] if P['lines'] and P['source']['mode']=='Pennylane' else None,
            source_specs=[{k:v for k,v in src.items() if k not in ('data','raw_b64')} for src in P['sources']])
        P['models'][bundle['id']]=bundle
        P['active_model']=bundle['id'];P['params']=params
        P['training_settings'].update(start=str(start),end=str(end))
        audit.trace('Version enregistrée',df,frame(bundle['training_data']),modele=bundle['id'])
        changed('Modèle enregistré : '+bundle['id'])
    if P['active_model']:
        m=P['models'][P['active_model']]
        if m.get('base_id')!=signature(df):
            st.warning('Le modèle actif provient d’une autre base ou période. Il reste inchangé tant que tu ne relances pas l’entraînement.')
        st.caption(f"Modèle actif {m['id']} · jusqu’au {m['train_end']} · base {m.get('base_id','ancienne version')[:12]}")
        st.dataframe(pd.DataFrame({'Variable':m['schema']['columns'],'Importance':m['model'].feature_importances_}).sort_values('Importance',ascending=False))


def validation_page():
    st.title('Validation chronologique')
    if st.button('Comprendre les réglages',type='tertiary'): explain(P['params'])
    daily=need_daily(); saved=P['training_settings']
    st.subheader('1. Découpage chronologique')
    a,b=st.columns(2)
    start=a.date_input('Apprendre depuis',pd.Timestamp(saved.get('start',daily.date.min())).date())
    end=b.date_input('Apprendre jusqu’au',pd.Timestamp(saved.get('end',daily.date.max())).date(),help='Dernier jour inclus, réserve finale comprise.')
    a,b,c=st.columns(3)
    initial=a.number_input('Historique initial (jours)',min_value=30,value=int(saved.get('initial',365)))
    step=b.number_input('Pas entre simulations (jours)',min_value=1,value=int(saved.get('step',90)))
    horizon=c.number_input('Horizon de chaque simulation (jours)',min_value=1,value=int(saved.get('horizon',30)))
    holdout=a.number_input('Réserve finale indépendante (jours)',min_value=1,value=int(saved.get('holdout',90)))
    window=b.selectbox('Fenêtre d’apprentissage',['Croissante','Glissante'],index=['Croissante','Glissante'].index(saved.get('window','Croissante')))
    with st.expander('Options avancées · délai',expanded=bool(saved.get('gap',0))):
        gap=st.number_input('Délai avant le début évalué (jours)',min_value=0,value=int(saved.get('gap',0)))
    if start<=end:
        st.caption(f'Réserve finale : {(pd.Timestamp(end)-pd.Timedelta(days=int(holdout)-1)).date():%d/%m/%Y} → {end:%d/%m/%Y}.')
    st.subheader('2. Mesure des erreurs')
    readings=['Journalier','Total de période','Cumul progressif']
    objective=st.radio('Quelle erreur minimiser ?',readings,index=readings.index(saved.get('objective','Journalier')),
        format_func=lambda x:'Erreur journalière' if x=='Journalier' else x,horizontal=True)
    st.caption('Les trois lectures restent disponibles. La période des cumuls ne modifie pas les erreurs journalières.')
    c,a=st.columns(2)
    period=a.selectbox('Période des cumuls',['Mois','Semaine','Trimestre','Blocs de N jours'],index=['Mois','Semaine','Trimestre','Blocs de N jours'].index(saved.get('period','Mois')))
    block=int(saved.get('block',7))
    if period=='Blocs de N jours':
        block=a.number_input('N jours par bloc',min_value=1,value=block)
    metric_options=['MAE','RMSE','MAPE','MdAPE','sMAPE']
    metric=c.selectbox('Critère à minimiser',metric_options,index=metric_options.index(saved.get('metric','MAE')),help='MAE et RMSE : euros. MAPE, MdAPE et sMAPE : pourcentage.')
    if metric in ('MAPE','MdAPE'):
        st.info('Les observations avec CA réel nul sont exclues de ce pourcentage, quelle que soit la prévision. Si toutes sont nulles, le score est indéfini.')
    st.subheader('3. Réglages du modèle')
    params={}
    with st.expander('Paramètres XGBoost manuels'):
        for k,v in P['params'].items():
            ceiling={'max_depth':16,'n_estimators':5000,'min_child_weight':5000,'reg_lambda':100}.get(k,1)
            params[k]=st.number_input(k,min_value=1 if isinstance(v,int) else .001,max_value=int(ceiling) if isinstance(v,int) else float(ceiling),value=v,key='param_'+k+'_'+str(v))
    compare=st.checkbox('Étudier l’influence d’un hyperparamètre',value=False)
    axis='Manuel'; grid_text=''
    if compare:
        axis=st.selectbox('Hyperparamètre à étudier',list(params))
        defaults={'n_estimators':'100;200;300','max_depth':'2;3;4;6','learning_rate':'0.025;0.05;0.1','subsample':'0.7;0.9;1','colsample_bytree':'0.7;0.9;1','min_child_weight':'1;3;6','reg_lambda':'1;2;5'}
        grid_text=st.text_input('Valeurs pour la courbe (séparer par ;)',value=defaults[axis],key='grid_'+axis)
        st.caption('Seules ces valeurs seront comparées ; tous les autres réglages restent identiques.')
    else:
        st.caption('Une seule configuration : les réglages manuels ci-dessus. Aucun tirage aléatoire.')
    go=st.button('Lancer la validation croisée',type='primary')
    if go:
        if start>end or start<daily.date.min().date() or end>daily.date.max().date(): raise ValueError('Choisir une période incluse dans les données récupérées.')
        merged=merge_external(daily,P['sources'])
        df=merged[merged.date.between(pd.Timestamp(start),pd.Timestamp(end))].reset_index(drop=True)
        exog=[c for c in df if c not in ['date','y']]
        protocol=dict(initial=int(initial),step=int(step),horizon=int(horizon),gap=int(gap),holdout=int(holdout),window=window,period=period,block=int(block),objective=objective,metric=metric)
        # Les erreurs de données doivent être signalées avant la recherche coûteuse.
        if df[exog].isna().any().any(): raise ValueError('Les imports complémentaires ne couvrent pas toute la période d’entraînement.')
        pbar=st.progress(0.,text='Recherche et validation chronologique…')
        with st.spinner('Calcul en cours…'):
            grid=None
            if axis!='Manuel':
                vals=list(dict.fromkeys(type(params[axis])(v.strip()) for v in grid_text.split(';')))
                ceiling={'max_depth':16,'n_estimators':5000,'min_child_weight':5000,'reg_lambda':100}.get(axis,1)
                if not 2<=len(vals)<=50 or any(not 0<x<=ceiling for x in vals): raise ValueError('Saisir 2 à 50 valeurs distinctes dans les limites autorisées.')
                grid=[{**params,axis:v} for v in vals]
            audit.context(base=signature(df),operation='Validation')
            audit.trace('Bornage de validation',merged,df,base=signature(df),protocole=protocol)
            bundle,cv,test,trials=train_pipeline(df,P['features'],exog,protocol,params,len(grid) if grid else 1,lambda x:pbar.progress(x),grid=grid,validate_only=True)
        P['training_settings']={**protocol,'start':str(start),'end':str(end)}
        P['evaluations']['pending']=dict(cv=records(cv),test=records(test),trials=records(trials),axis=axis,bundle=bundle,signature=signature(df))
        changed('Validation terminée. Aucun réglage de production n’a été modifié.')
    evaluation=P['evaluations'].get('pending') or P['evaluations'].get(P['active_model'])
    if evaluation:
        if evaluation.get('signature'):
            saved_df=merge_external(daily,P['sources'])
            saved_df=saved_df[saved_df.date.between(pd.Timestamp(start),pd.Timestamp(end))].reset_index(drop=True)
            if signature(saved_df)!=evaluation['signature']:
                st.warning('Ces scores sont archivés : la période ou la base actuelle diffère. Relancer la validation pour les actualiser.')
        bundle=evaluation.get('bundle') or P['models'][P['active_model']]
        st.caption('Résultats sauvegardés · base '+evaluation.get('signature','ancienne version')[:12])
        proto=bundle['protocol']
        trials=pd.DataFrame(evaluation['trials']).sort_values('score',kind='stable')
        unit='€' if proto['metric'] in ('MAE','RMSE') else '%'
        st.caption(f"Score des configurations : {proto['metric']} ({unit}) · {proto['objective']} · minimum recherché.")
        axis_saved=evaluation.get('axis','Manuel')
        if axis_saved not in ('Manuel','Recherche automatique') and axis_saved in trials:
            st.plotly_chart(validation_chart(trials,axis_saved,proto['metric'],proto['objective']),use_container_width=True)
            best=trials.iloc[0]; worst=trials.iloc[-1]
            st.success(f"Meilleure valeur testée : {axis_saved} = {best[axis_saved]:g} · {proto['metric']} = {best.score:,.2f} {unit}. Plus bas = meilleur.")
            if worst.score>0:
                st.caption(f'Écart par rapport au score le plus élevé : {(worst.score-best.score)/worst.score:.1%} de réduction de l’erreur.')
            if best.score>0:
                trials['Écart au meilleur (%)']=100*(trials.score-best.score)/best.score
        st.write('Configuration évaluée / recommandée')
        st.json(bundle['params'],expanded=False)
        if evaluation is P['evaluations'].get('pending'):
            if st.button('Appliquer ces réglages à Entraînement',disabled=P['params']==bundle['params'] or (evaluation.get('signature') and signature(saved_df)!=evaluation['signature'])):
                P['params']=deepcopy(bundle['params'])
                changed('Réglages appliqués. Relancer Entraînement pour créer un nouveau modèle.')
                st.rerun()
        st.caption('Le test final est réservé à la vérification du modèle ; ne pas l’utiliser pour choisir de nouveaux réglages.')
        choice=st.radio('Résultats à afficher',['Validation de sélection','Test final indépendant'],horizontal=True)
        pred=frame(evaluation['test' if choice=='Test final indépendant' else 'cv'])
        proto=bundle['protocol']
        tables,totals,trajectory=score_tables(pred,proto['period'],proto['block'])
        errors=daily_errors(pred)
        daily_score=tables.loc[(tables.Lecture=='Journalier') & (tables.Modèle=='XGBoost'),'MAE'].iloc[0]
        st.metric('Erreur absolue moyenne par jour (MAE)',f'{daily_score:,.2f} €')
        st.caption(f'{choice} · Chaque journée de chaque simulation compte séparément, même si les périodes se chevauchent.')
        st.dataframe(tables,hide_index=True)
        st.caption('Biais = réel − prévu. MAPE et MdAPE : réels nuls exclus, score indéfini si tous sont nuls. SMAPE : contribution 0 lorsque réel et prévu valent 0. WAPE non défini si tous les réels valent 0. Les totaux partiels restent inclus et sont marqués dans le détail.')
        selected=st.selectbox('Simulation à tracer',pred.fold.unique())
        f=pred[pred.fold==selected]
        st.plotly_chart(chart(f,baseline='baseline',title='CA HT quotidien – simulation '+str(selected)),use_container_width=True)
        st.subheader('Erreurs journalières · simulation '+str(selected))
        st.caption('Écart = réel − prévu. Un écart positif indique une sous-estimation. Le pourcentage reste vide si le réel vaut zéro.')
        st.dataframe(errors.loc[errors['Simulation']==selected].drop(columns='Simulation'),hide_index=True)
        t=trajectory[trajectory.fold==selected]
        st.plotly_chart(chart(t,real='real_cum',pred='pred_cum',baseline='baseline_cum',title='Cumuls remis à zéro à chaque période'),use_container_width=True)
        st.dataframe(totals,hide_index=True)
        st.caption('Bande indicative calibrée sur les résidus de validation de sélection ; couverture mesurée séparément sur le test final : '+', '.join(f'{float(k):.0%} nominal → {v:.1%} observé' for k,v in bundle['coverage_holdout'].items()))
        trials=trials.assign(Métrique=proto['metric'],Unité=unit,Lecture=proto['objective'])
        st.dataframe(trials,hide_index=True)
        st.download_button('Exporter les résultats de validation',excel_bytes({'Scores':tables,'Prévisions':pred,'Erreurs journalières':errors,'Totaux':totals,'Cumuls':trajectory,'Configurations':trials}),'validation.xlsx')


def select_model():
    if not P['models']: st.info('Entraîner un modèle au préalable.'); st.stop()
    ids=list(P['models'])
    key=st.selectbox('Version du modèle',ids,index=ids.index(P['active_model']) if P['active_model'] in ids else 0,
        format_func=lambda k:f"{k} · entraîné jusqu’au {P['models'][k]['train_end']}")
    return P['models'][key]


def prediction_page():
    st.title('Prévisions')
    bundle=select_model()
    st.caption(f"Modèle {bundle['id']} · base {bundle.get('base_id','ancienne version')[:12]} · {bundle.get('source_snapshot',{}).get('mode','source historique')}")
    if bundle.get('source_snapshot',P['source'])!=P['source'] or bundle['target_signature']!=target_signature(P):
        st.warning('Le modèle sélectionné utilise une autre source ou sélection comptable. La prévision conserve sa base d’origine.')
    st.caption('Le calendrier et les fériés sont recréés automatiquement avec les paramètres sauvegardés du modèle.')
    origin=pd.Timestamp(bundle['train_end']); a,b=st.columns(2)
    start=a.date_input('Première date prédite',value=(origin+pd.Timedelta(days=1)).date())
    end=b.date_input('Dernière date prédite',value=(origin+pd.Timedelta(days=30)).date())
    if start<=origin.date() or end<start:
        st.info('Choisir une période après la fin d’apprentissage du modèle.'); return
    depth=history_depth(bundle['cfg'])
    needed_start=origin+pd.Timedelta(days=1) if depth else pd.Timestamp(start)
    if (pd.Timestamp(end)-needed_start).days>3660: raise ValueError('Horizon limité à dix ans.')
    future=pd.DataFrame({'date':pd.date_range(needed_start,end)})
    st.caption(f'Calendrier nécessaire : {needed_start.date()} → {end}. '+('Les jours intermédiaires sont nécessaires aux retards.' if depth else ''))
    complete=True
    if bundle['exog']:
        st.subheader('Variables complémentaires pour les dates prédites')
        for spec in bundle['source_specs']:
            with st.expander('Importer '+spec['name'],expanded=True):
                template=future.copy()
                existing=next((s for s in P['sources'] if s['name']==spec['name']),None)
                if existing: template=template.merge(frame(existing['data']),on='date',how='left')
                for c in spec['columns']:
                    full=spec['name']+'__'+c
                    template[c]=template[full] if full in template else np.nan
                template=template[['date']+spec['columns']].rename(columns={'date':spec['date_col']})
                st.download_button('Télécharger la trame à compléter',excel_bytes({'Donnees':template}),f"prevision_{spec['name']}.xlsx",key='tpl_'+spec['name'])
                imported=import_external('future_'+bundle['id']+'_'+spec['name'],spec)
                if imported is None: complete=False
                else:
                    prior=future
                    future=future.merge(frame(imported['data']),on='date',how='left',validate='one_to_one')
                    audit.trace('Fusion future · '+spec['name'],prior,future,modele=bundle['id'])
        if not complete: st.info('Importer chaque source attendue pour activer la prédiction.')
        elif future[bundle['exog']].isna().any().any():
            complete=False
            st.warning('Dates incomplètes dans les fichiers : aucune prédiction ne sera lancée.')
    level=st.selectbox('Bande indicative',['Sans bande','80 %','95 %'] if bundle.get('bands') else ['Sans bande'])
    if st.button('Créer et conserver cette prévision',disabled=not complete,type='primary'):
        audit.context(modele=bundle['id'],base=bundle.get('base_id'),origine=bundle['train_end'])
        values=forecast(bundle,future)
        result=future[['date']].copy(); result['pred']=values
        if level!='Sans bande':
            q=bundle['bands']['0.8' if level=='80 %' else '0.95']
            result['lower']=result.pred-q; result['upper']=result.pred+q
        visible=result[result.date>=pd.Timestamp(start)]
        audit.trace('Période de prévision affichée',result,visible)
        result=visible
        run={'id':uuid.uuid4().hex[:12],'model_id':bundle['id'],'created_at':stamp(),'origin':bundle['train_end'],
            'start':str(start),'end':str(end),'band':level,'inputs':records(future),'predictions':records(result),'target_signature':bundle['target_signature']}
        P['runs'].append(run); st.session_state.selected_run=run['id']
        changed('Prévision enregistrée.'); st.rerun()
    if P['runs']:
        runs=[r for r in P['runs'] if r['model_id']==bundle['id']]
        if not runs:return
        run=st.selectbox('Prévision conservée',runs,index=len(runs)-1,format_func=lambda r:r['start']+' → '+r['end']+' · '+r['id'])
        display_run(run)


def comparison(run):
    df=frame(run['predictions'])
    m=P['models'][run['model_id']]
    if P['daily'] and run['target_signature']==target_signature(P) and m.get('source_snapshot',P['source'])==P['source']:
        df=df.merge(frame(P['daily']).rename(columns={'y':'real'}),on='date',how='left',validate='one_to_one')
    else: df['real']=np.nan
    df['real']=df.date.dt.strftime('%Y-%m-%d').map(m.get('actuals',{})).combine_first(df.real)
    df['ecart']=df.real-df.pred
    df['ecart_pct']=np.where(np.abs(df.pred)>1e-9,100*df.ecart/np.abs(df.pred),np.nan)
    return df


def display_run(run):
    m=P['models'][run['model_id']]
    audit.context(modele=m['id'],base=m.get('base_id'),prevision=run['id'])
    first=date.fromisoformat(run['start']);last=min(date.today(),date.fromisoformat(run['end']))
    if first<=last and (m.get('anchor') or m.get('ledger_anchor') or ('source_snapshot' not in m and P['source'].get('mode')=='Pennylane' and P['lines'])):
        with st.expander('Actualiser le réel Pennylane'):
            anchor=m.get('anchor') or m.get('ledger_anchor')
            if not anchor and st.checkbox('Je confirme le dossier Pennylane de cet ancien modèle'): anchor=P['lines'][0]['id']
            known=set(m.get('actuals',{}))
            start=next((x.date() for x in pd.date_range(first,last) if str(x.date()) not in known),first)
            dates_sel=st.date_input('Période complète',(start,last),min_value=first,max_value=last)
            client=connection('pl_actual')
            if st.button('Récupérer le CA réel',disabled=not client or not anchor or len(dates_sel)!=2):
                proof=client.paginate('ledger_entry_lines',[{'field':'id','operator':'eq','value':str(anchor)}])
                if not any(str(e['id'])==str(anchor) for e in proof):raise ValueError('Écriture témoin absente : vérifier le dossier.')
                lines=client.snapshot(*dates_sel)
                daily,_=aggregate(select_lines(lines,m['account_config']),*dates_sel)
                updated={**m.get('actuals',{}),**{str(d.date()):float(y) for d,y in daily.itertuples(index=False)}}
                audit.trace('Actualisation du réel',pd.DataFrame(list(m.get('actuals',{}).items()),columns=['date','real']),pd.DataFrame(list(updated.items()),columns=['date','real']))
                m.update(actuals=updated,anchor=anchor)
                changed('Réel actualisé sans réentraînement.')
    df=comparison(run)
    audit.trace('Comparaison et écarts',frame(run['predictions']),df)
    st.caption(f"Prévision {run['id']} · origine des données {run['origin']} · créée {run['created_at']} · modèle {run['model_id']}")
    if run['target_signature']!=target_signature(P): st.warning('Les comptes / journaux ont changé depuis cette prévision : seuls les réels actualisés pour ce modèle sont repris.')
    a,b,c=st.columns(3)
    a.metric('Total prévu',f'{df.pred.sum():,.2f} €')
    observed=df[df.real.notna()]
    b.metric('Réel disponible',f'{observed.real.sum():,.2f} €' if len(observed) else '—')
    c.metric('Écart sur jours comparables',f'{observed.ecart.sum():+,.2f} €' if len(observed) else '—')
    st.plotly_chart(chart(df,lower='lower',upper='upper',band_label='Bande indicative '+run['band']),use_container_width=True)
    if run['band']!='Sans bande': st.caption('Bande empirique indicative quotidienne, sans garantie de couverture future ni de couverture du cumul.')
    period=st.selectbox('Cumuls affichés',['Mois','Semaine','Trimestre','Blocs de N jours'],key='period_'+run['id'])
    block=st.number_input('Nombre de jours par bloc',min_value=1,value=7,key='block_'+run['id']) if period=='Blocs de N jours' else 7
    from modeling import period_keys
    cum=df.copy(); cum['period']=period_keys(cum.date,period,int(block))
    cum['pred_cum']=cum.groupby('period').pred.cumsum()
    # Après une date inconnue, ne pas afficher un cumul réel artificiellement partiel.
    cum['real_cum']=cum.groupby('period').real.transform(lambda s:s.cumsum(skipna=False))
    audit.trace('Cumuls de prévision',df,cum)
    st.plotly_chart(chart(cum,real='real_cum',pred='pred_cum',title='CA HT cumulé'),use_container_width=True)
    st.dataframe(df,hide_index=True)
    st.download_button('Exporter prévision, réel et cumuls',excel_bytes({'Quotidien':df,'Cumuls':cum,'Hypotheses':frame(run['inputs'])}),f"prevision_{run['id']}.xlsx",key='export_'+run['id'])
    day=st.selectbox('Journée à expliquer',df.date.dt.strftime('%Y-%m-%d'))
    if st.button('Expliquer cette journée'):
        from xgboost import DMatrix
        inp=frame(run['inputs'])
        x=forecast(m,inp[inp.date<=pd.Timestamp(day)],matrix=True).tail(1).drop(columns='date')
        parts=m['model'].get_booster().predict(DMatrix(x.to_numpy()),pred_contribs=True)[0]
        st.caption(f'Base {parts[-1]:,.2f} € · prévision {sum(parts):,.2f} € · contributions du modèle, pas des causes.')
        contrib=pd.DataFrame({'Variable':x.columns,'Valeur':x.iloc[0].values,'Contribution €':parts[:-1]}).sort_values('Contribution €',key=abs,ascending=False)
        audit.trace('Contributions de la journée',x,contrib,date=day)
        st.dataframe(contrib)
    with st.expander('Chemin dans un arbre réel'):
        booster=m['model'].get_booster()
        tree=st.number_input('Numéro d’arbre',1,booster.num_boosted_rounds(),1)
        if st.button('Suivre la décision'):
            inp=frame(run['inputs'])
            row=forecast(m,inp[inp.date<=pd.Timestamp(day)],matrix=True).iloc[-1].drop('date')
            node=json.loads(booster.get_dump(dump_format='json')[tree-1])
            path=[]
            while 'leaf' not in node:
                i=int(node['split'][1:])
                value=np.float32(row.iloc[i])
                threshold=np.float32(node['split_condition'])
                side='yes' if value<threshold else 'no'
                path.append({'Variable':row.index[i],'Valeur':float(value),'Test':f'< {threshold}','Réponse':'Oui' if side=='yes' else 'Non'})
                node=next(c for c in node['children'] if c['nodeid']==node[side])
            if path: st.dataframe(pd.DataFrame(path),hide_index=True)
            st.write(f"Correction apportée par cet arbre : {node['leaf']:+.3f} €")
    return df


def followup_page():
    st.title('Écarts & questionnaire')
    if not P['runs']: st.info('Créer une prévision au préalable.'); return
    ids=[r['id'] for r in P['runs']]
    index=ids.index(st.session_state.get('selected_run')) if st.session_state.get('selected_run') in ids else len(ids)-1
    selected=st.selectbox('Prévision à suivre',ids,index=index)
    run=next(r for r in P['runs'] if r['id']==selected)
    df=display_run(run)
    threshold=st.number_input('Écart minimum en euros',min_value=0.,value=100.)
    top=st.number_input('Nombre de dates par classement',min_value=1,max_value=100,value=10)
    a,b=st.columns(2)
    a.subheader('Écarts positifs'); a.dataframe(df[df.ecart>threshold].nlargest(int(top),'ecart')[['date','real','pred','ecart','ecart_pct']],hide_index=True)
    b.subheader('Écarts négatifs'); b.dataframe(df[df.ecart<-threshold].nsmallest(int(top),'ecart')[['date','real','pred','ecart','ecart_pct']],hide_index=True)
    st.subheader('Analyser une date ou une période')
    dates_options=df.date.dt.strftime('%Y-%m-%d').tolist()
    chosen=st.selectbox('Date à analyser',dates_options)
    if st.button('Analyser cette date'):
        st.session_state['note_start']=pd.Timestamp(chosen).date(); st.session_state['note_end']=pd.Timestamp(chosen).date()
    notes=[n for n in P['notes'] if n['run_id']==selected]
    options=['Nouvelle fiche']+[n['id'] for n in notes]
    edit=st.selectbox('Fiche existante à modifier',options,format_func=lambda v: v if v=='Nouvelle fiche' else next(n['start']+' → '+n['end']+' · '+n['status'] for n in notes if n['id']==v))
    existing=next((n for n in notes if n['id']==edit),None)
    default=existing or {'start':chosen,'end':chosen,'causes':[],'comment':'','action':'','status':'À analyser','complete':True,'closed':False}
    with st.form('questionnaire_'+edit):
        a,b=st.columns(2)
        begin=a.date_input('Début de la fiche',value=pd.Timestamp(default['start']).date(),key='note_start' if not existing else 'edit_start_'+edit)
        end=b.date_input('Fin de la fiche',value=pd.Timestamp(default['end']).date(),key='note_end' if not existing else 'edit_end_'+edit)
        complete=st.checkbox('Données comptables vérifiées',value=default['complete'])
        closed=st.checkbox('Fermeture / horaires réduits',value=default['closed'])
        causes=st.multiselect('Causes supposées',['Promotion','Événement local','Météo','Personnel','Rupture / approvisionnement','Saisie comptable','Autre'],default=default['causes'])
        comment=st.text_area('Explication / constat',value=default['comment'])
        action=st.text_area('Action décidée',value=default['action'])
        status=st.selectbox('Statut',['À analyser','En cours','Expliqué','Action terminée'],index=['À analyser','En cours','Expliqué','Action terminée'].index(default['status']))
        if st.form_submit_button('Enregistrer la fiche',type='primary'):
            if begin>end: raise ValueError('Dates de fiche inversées.')
            part=df[df.date.between(pd.Timestamp(begin),pd.Timestamp(end))]
            if part.empty: raise ValueError('Choisir une période incluse dans la prévision.')
            if begin<df.date.min().date() or end>df.date.max().date(): raise ValueError('La fiche doit rester dans la période prévue.')
            note={'id':existing['id'] if existing else uuid.uuid4().hex[:12],'run_id':selected,'model_id':run['model_id'],'start':str(begin),'end':str(end),
                'complete':complete,'closed':closed,'causes':causes,'comment':comment,'action':action,'status':status,'updated_at':stamp(),
                'created_at':existing['created_at'] if existing else stamp(),'gap_at_save':float(part.ecart.sum()) if part.real.notna().any() else None,
                'observed_days_at_save':int(part.real.notna().sum())}
            previous=pd.DataFrame(P['notes'])
            P['notes']=[n for n in P['notes'] if n['id']!=note['id']]+[note]
            audit.trace('Questionnaire · enregistrement',previous,pd.DataFrame(P['notes']))
            changed('Fiche enregistrée.'); st.rerun()
    st.caption('Les réponses expliquent les écarts ; elles ne modifient ni le modèle ni les prévisions déjà émises.')
    if notes:
        export=pd.DataFrame(notes); export['causes']=export.causes.map(lambda x:', '.join(x))
        st.dataframe(export,hide_index=True)
        st.download_button('Exporter les fiches',excel_bytes({'Questionnaires':export}),'questionnaires.xlsx')


def project_page():
    st.title('Projet & sauvegardes')
    name=st.text_input('Nom du dossier',value=P['name'])
    if st.button('Enregistrer le nom'):
        P['name']=name; changed()
    st.download_button('Télécharger le projet complet',dump_project(P),'projet_previsions.zip',mime='application/zip',type='primary')
    st.caption('Contient les données, imports originaux, paramètres, modèles, tests, prévisions et questionnaires. Aucun secret. Ce ZIP sert à reprendre le travail ; il est distinct du ZIP du code de l’application.')
    uploaded=st.file_uploader('Restaurer un projet exporté',type=['zip'])
    confirm=st.checkbox('Remplacer le projet de cette session par le fichier importé')
    if st.button('Restaurer le projet',disabled=uploaded is None or not confirm):
        restored=load_project(uploaded.getvalue())
        reset_project(restored)
    backend=cloud()
    if backend:
        st.success('Stockage distant configuré. Les actions d’enregistrement sauvegardent automatiquement le projet.')
        if st.button('Sauvegarder maintenant'):
            if st.session_state.get('cloud_blocked'): raise ValueError('Recharger la version distante après avoir exporté votre ZIP ; la sauvegarde est bloquée pour éviter un conflit.')
            changed('Projet enregistré.')
        if st.button('Recharger la version distante'):
            remote,version=backend.load()
            if remote is None: raise ValueError('Aucun projet distant enregistré.')
            st.session_state.cloud_version=version; st.session_state.cloud_blocked=False
            reset_project(remote,dirty=False)
    else:
        st.info('Mode portable : télécharger le projet ZIP avant de fermer la session. Pour retrouver automatiquement les données, configurer Supabase en suivant le README.')
    if P['models']:
        st.subheader('Versions conservées')
        st.dataframe(pd.DataFrame([{k:b[k] for k in ['id','train_start','train_end','created_at','fingerprint']} for b in P['models'].values()]),hide_index=True)
    st.subheader('Rappel des règles')
    st.write('Les jours sans écritures valent zéro. Les variables complémentaires doivent couvrir toutes les dates requises. Actualiser les données ne réentraîne pas le modèle. Une ancienne prévision reste inchangée ; seul le réel comparé évolue.')


def reset_project(project,dirty=True):
    audit.clear()
    keep={k:st.session_state[k] for k in ['authenticated','cloud_version','cloud_blocked'] if k in st.session_state}
    st.session_state.clear(); st.session_state.update(keep)
    st.session_state.project=project; st.session_state.initialized=True; st.session_state.dirty=dirty
    st.rerun()


authenticate()
if not st.session_state.get('initialized'):
    st.session_state.project=new_project()
    st.session_state.cloud_version=None
    try:
        store=cloud()
        if store:
            remote,version=store.load()
            if remote is not None: st.session_state.project=remote
            st.session_state.cloud_version=version
    except ValueError as e:
        st.session_state.cloud_blocked=True; st.session_state.cloud_error=str(e)
    st.session_state.initialized=True
P=st.session_state.project
st.sidebar.image(LOGO,width=90)
st.sidebar.title('Precap V2')
admin=secret('ADMIN_CODE')
audit.panel(admin if admin and str(admin)!=str(secret('APP_PASSWORD')) else None)
st.sidebar.caption(P['name'])
page=st.sidebar.radio('Parcours',['Données & comptes','Variables','Validation','Entraînement','Prévisions','Écarts & questionnaire','Projet & sauvegardes'])
st.sidebar.caption(f"{len(P['daily'])} jours · {len(P['models'])} modèles · {len(P['runs'])} prévisions")
if st.session_state.get('cloud_error'): st.sidebar.error(st.session_state.cloud_error)
if st.session_state.get('dirty'): st.sidebar.warning('Modifications à sauvegarder : exporter le projet ou utiliser le stockage distant.')
if not cloud(): st.sidebar.caption('Mode portable · export ZIP nécessaire pour conserver le travail.')
try:
    audit.context(page=page,dossier=P['name'],source=P['source'])
    {'Données & comptes':source_page,'Variables':variables_page,'Validation':validation_page,'Entraînement':train_page,'Prévisions':prediction_page,'Écarts & questionnaire':followup_page,'Projet & sauvegardes':project_page}[page]()
    audit.footer()
except (ValueError,KeyError,TypeError) as e:
    st.error(str(e))
except Exception:
    st.error('Une opération a échoué. Vos données en session sont conservées : exportez le projet depuis Projet & sauvegardes. Vérifiez le format du fichier ou la connexion.')

