import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from xgboost.callback import TrainingCallback

labels={'n_estimators':'Nombre d’arbres','max_depth':'Profondeur maximale','learning_rate':'Pas de correction','subsample':'Lignes par arbre','colsample_bytree':'Variables par arbre','min_child_weight':'Poids minimal par branche','reg_lambda':'Régularisation des feuilles'}

def lights(done,total):
    count=min(40,total)
    return ' '.join('🟦' if (i+1)*total<=done*count else '▫️' for i in range(count))

class Progress(TrainingCallback):
    def __init__(self,total):
        self.slot=st.empty();self.total=total
    def after_iteration(self,model,epoch,evals_log):
        n=epoch+1
        if n==1 or n==self.total or n%max(1,self.total//20)==0:
            self.slot.caption(f'{n} / {self.total} arbres construits · progression réelle')
            self.slot.markdown(f'**{n} / {self.total} arbres**  \n'+lights(n,self.total))
        return False

@st.dialog('Comprendre un réglage')
def explain(params):
    k=st.selectbox('Paramètre',list(params),format_func=lambda x:labels[x]+' · '+x)
    v=params[k]
    st.caption('Illustration pédagogique · aucun changement du modèle')
    if k=='max_depth':
        d=st.slider('Profondeur',1,12,min(12,int(v)))
        st.write(f'Au maximum {2**d:,} feuilles. Chaque niveau ajoute une question possible.')
        svg=''
        for i in range(min(d,5)+1):
            for j in range(2**i):
                x=(j+.5)*480/2**i;y=10+i*34
                if i:svg+=f'<line x1="{x}" y1="{y}" x2="{(j//2+.5)*480/2**(i-1)}" y2="{y-34}" stroke="#8baecf"/>'
                svg+=f'<circle cx="{x}" cy="{y}" r="4" fill="#287bd4"/>'
        st.write('Arbre de décision : chaque niveau représente une question supplémentaire.')
        st.html(f'<svg viewBox="0 0 480 195">{svg}</svg>')
        st.caption('● Nœud : décision ou feuille · trait : branche reliant deux niveaux.')
        if d>5: st.caption('Seuls les cinq premiers niveaux sont dessinés.')
    elif k in ('subsample','colsample_bytree'):
        rate=st.slider('Proportion',0.01,1.,float(v))
        seed=st.number_input('Arbre illustré',1,100,1)
        n=12 if k=='subsample' else 8
        selected=np.random.default_rng(seed).choice(n,max(1,round(n*rate)),replace=False)
        st.text('\n'.join(' '.join('🟦' if (i if n==12 else j) in selected else '⬜' for j in range(8)) for i in range(12)))
        st.caption('Bleu : lignes ou colonnes retenues pour cet arbre ; blanc : exclues. Un autre tirage peut donner une autre sélection.')
    elif k in ('learning_rate','n_estimators'):
        n=st.slider('Arbres',1,500,min(500,params['n_estimators']))
        r=st.slider('Pas de correction',.001,1.,float(params['learning_rate']),.001)
        fig=go.Figure()
        fig.add_scatter(x=list(range(n+1)),y=1000-500*(1-r)**np.arange(n+1),name='Estimation illustrée')
        fig.add_scatter(x=list(range(n+1)),y=[1000]*(n+1),name='Cible (1 000 €)',line={'dash':'dash'})
        fig.update_layout(title='Corrections successives',xaxis_title='Nombre d’arbres',yaxis_title='Estimation (€)',showlegend=True)
        st.plotly_chart(fig,use_container_width=True)
        st.write('Exemple : chaque arbre corrige une fraction de l’écart restant. Un pas plus petit nécessite souvent plus d’arbres. Des arbres supplémentaires peuvent aussi dégrader la validation.')
    elif k=='min_child_weight':
        w=st.slider('Poids minimal',1,100,min(100,int(v)))
        fig=go.Figure()
        fig.add_bar(x=['Branche A','Branche B'],y=[4,16],name='Poids de la branche')
        fig.add_bar(x=['Branche A','Branche B'],y=[w,w],name='Poids minimal requis')
        fig.update_layout(title='Condition de séparation',xaxis_title='Branche',yaxis_title='Somme des hessiens (poids)',barmode='group',showlegend=True)
        st.plotly_chart(fig,use_container_width=True)
        st.write('Séparation admissible sur ce critère.' if w<=4 else 'Séparation refusée : une branche est trop légère.')
        st.caption('Somme des dérivées secondes : ici, avec l’erreur quadratique sans pondération, une ligne vaut un.')
    else:
        r=st.slider('Pénalité L2',0.,100.,min(100.,float(v)))
        fig=go.Figure()
        fig.add_bar(x=['Sans pénalité','Avec pénalité L2'],y=[100.,1000/(10+r)],name='Correction de la feuille')
        fig.update_layout(title='Influence de la régularisation L2',xaxis_title='Réglage',yaxis_title='Correction illustrée (€)',showlegend=True)
        st.plotly_chart(fig,use_container_width=True)
        st.write('Exemple : pour une feuille de poids 10, augmenter la pénalité atténue sa correction.')
