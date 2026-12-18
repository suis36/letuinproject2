# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 10:20:26 2026

@author: Admin
"""

import pandas as pd
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import MinMaxScaler


#%% 1. EDA(데이터 탐색)

path_pecvd = "data/pjt2_eqp_paramters.xlsx"
path_coord = "data/pjt2_coordinate.xlsx"
path_thk = "data/pjt2_thickness.xlsx"

# 1. 데이터 전처리
def load_data(stepname = 'depo'):
    df_all = pd.read_excel(path_pecvd, engine='openpyxl') #[16815, 84]
    df_pecvd = df_all[df_all['chA_VIR_Step_Name']=='Depo'] #step이 depo인 행만 추출 [547, 84]
    df_pecvd.dropna(axis = 1, inplace = True) #81개의 열은 결측치 x, 3개의 열은 전부 결측치 [547, 81]
    
    df_pecvd = df_pecvd[df_pecvd["chA_AO_mfc2_setpoint_Si2H6"] != 0] #Si2H6 설정값이 0인, 증착이 안되는 행 제거 [541, 81]
    
    df_pecvd['chA_VIR_APC_Setpoint'] \
        = df_pecvd['chA_VIR_APC_Setpoint'].str.split(' ').str[1] #Automatic Pressure Controller 데이터가 문자열 ex. Position 100.0 0
    df_pecvd['chA_VIR_APC_Setpoint'] \
        = df_pecvd['chA_VIR_APC_Setpoint'].astype('int') #Automatic Pressure Controller 데이터 정수형으로 변경
    df_pecvd = df_pecvd.drop(columns= \
        [c for c in df_pecvd.columns if df_pecvd[c].nunique() <= 1]) #변화가 없는 열 제거 [541, 46]
    df_pecvd = df_pecvd.reset_index() #index가 1397에서 시작, 0부터 시작하는 index 만들기

    # Wafer 자료
    df_coord = pd.read_excel(path_coord, engine='openpyxl') #Wafer Map 좌표 [49, 3]
    df_thk = pd.read_excel(path_thk, engine='openpyxl') #Wafer Map 좌표에 따른 THK, Wafer 18개 + Prerun 1개 [49, 20]
    
    #df_thk.columns
    df_thk.columns = [s.strip() for s in df_thk.columns] #열 제목에 존재하는 공백 제거
    df_waf = pd.concat([df_coord, df_thk.iloc[:, 1:]], axis = 1) #df_coord & df_thk 합치기
    df_recipe = setpoint_pro(df_pecvd, df_waf) #
    df_recipe['WaferNo'] = df_recipe['WaferNo'].str.split('_').str[3]
    
    return df_pecvd, df_waf, df_recipe

def setpoint_pro(df_pecvd, df_waf):
    setpoint=[
    'chA_VIR_Recipe_Name', # Recipe_Name    문자형식이고 시계열시 순서가 1 ~ 18이 아님 2,3,4,5,     18, 1 ?
    'chA_AO_mfc2_setpoint_Si2H6', # 가스유랑 Si2H6    시투에이치식스  다이 실란
    'chA_AO_mfc3_setpoint_N2O',  # N2O O는 영문 대문자 산화막(Si2H6)·질화/산질화막 특성이나 증착률, 웨이퍼 간 균일도(Uniformity)에 영향
    'chA_AO_mfc10_setpoint_TN2', #TN2
    'chA_VIR_APC_Setpoint',  # Pressure
    'USER RF SET',   #Power   기존 recipe랑 다름
    'chA_VIR_Heater_Temp_Set' ]  #Temp        
   
    flow = ['chA_AI_mfc2_flow_Si2H6', # Si2H6
           'chA_AI_mfc3_flow_N2O',   # N2O는 화학식으로 아산화질소(Nitrous Oxide)
           'chA_AI_mfc10_flow_TN2', 
           'chA_AI_Manometer_Pressure',
           'FORWARD POWER',   #Power
           'chA_VIR_Heater_Temp'  #Temp  
           ]
    
    df_t = df_pecvd[setpoint + flow] #gas flow, pressure, power, temp. set point와 실측값만 모으기
    # 컬럼명 수정
    df_t.columns=['WaferNo', 'rep_Si2H6', 'rep_N2O', 'rep_TN2', 'rep_Pressure', 'rep_Power', \
                  'rep_Temp','flow_Si2H6', 'flow_N2O', 'flow_TN2', 'flow_Pressure', 'flow_Power', 'flow_Temp']

    #df_t에 가운데 두께 평균(cmean), 전제 두께 평균(tmean), 균일도(unif) 열 붙이기
    tmean_list = []
    cmean_list = []
    unif_list = []
    
    for w in df_t['WaferNo']:
        wno = w.split('_')[3]
        tdf = df_waf['Run#' + wno] #
        
        cmean = tdf.iloc[:25].mean()
        tmean = tdf.mean()
        tuni = (tdf.max() - tdf.min())/(tdf.max() + tdf.min()) * 100
        tmean_list.append(tmean)
        cmean_list.append(cmean)
        unif_list.append(tuni)
    
    df_t['waf_mean'] = tmean_list
    df_t['waf_cmean'] = cmean_list
    df_t['waf_uniformity'] = unif_list
    
    return df_t

def recipe_comb_pro(df_recipe):

    # 1. WaferNo를 문자열로 변환
    df_recipe = df_recipe.copy()
    wafer_col = df_recipe.columns[0]
    recipe_cols = df_recipe.columns[1:7].tolist()

    df_recipe[wafer_col] = df_recipe[wafer_col].astype(str)

    # 2. WaferNo별 최빈값 추출
    df_mode = (
        df_recipe
        .groupby(wafer_col)[recipe_cols]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
        .reset_index()
    )

    # 3. 동일한 Recipe 조합끼리 WaferNo 합치기
    result = []

    for _, row in df_mode.iterrows():

        recipe_values = row[recipe_cols].tolist()
        wafer_no = row[wafer_col]

        found = False

        for item in result:

            if all(item[col] == val for col, val in zip(recipe_cols, recipe_values)):
                item[wafer_col] += ', ' + wafer_no
                found = True
                break

        if not found:
            new_row = {
                wafer_col: wafer_no,
                **dict(zip(recipe_cols, recipe_values))
            }
            result.append(new_row)

    df_rep_comb = pd.DataFrame(result)

    # 4. WaferNo 오름차순 정렬
    def wafer_sort_key(x):
        return min(int(w.strip()) for w in x.split(','))
    
    df_rep_comb = df_rep_comb.sort_values(
        by=wafer_col,
        key=lambda s: s.map(wafer_sort_key)
    ).reset_index(drop=True)
    
    # WaferNo 내부 번호도 오름차순 정렬
    df_rep_comb[wafer_col] = df_rep_comb[wafer_col].apply(
        lambda x: ', '.join(
            sorted(x.split(', '), key=lambda w: int(w))
        )
    )

    # 5. 6개 Recipe 설정값 중 하나만 다른 조합 추출
    diff_result = []

    for i in range(len(df_rep_comb)):
        for j in range(i+1, len(df_rep_comb)):

            diff = df_rep_comb.iloc[i][recipe_cols] != df_rep_comb.iloc[j][recipe_cols]

            if diff.sum() == 1:
                diff_col = diff[diff].index[0]

                diff_result.append({
                    'Recipe 1': df_rep_comb.iloc[i][wafer_col],
                    'Recipe 2': df_rep_comb.iloc[j][wafer_col],
                    'Different Variable': diff_col,
                    'Value 1': df_rep_comb.iloc[i][diff_col],
                    'Value 2': df_rep_comb.iloc[j][diff_col]
                })

    df_diff = pd.DataFrame(diff_result)

    return df_rep_comb, df_diff

'''
df_pecvd, df_waf, df_recipe = load_data()
'''

#%% 2. ANOVA

def anova_pro(df_waf, target):
    
    anovali = []

    wafer_cols = df_waf.columns[3:]

    for col in wafer_cols:
        f_val, p_val = stats.f_oneway(df_waf[col], df_waf[target])
        anovali.append([p_val, f_val])

    df_anova = pd.DataFrame(
        anovali,
        columns=['p-value', 'f-value'],
        index=wafer_cols
    )

    df_sorted = df_anova.sort_values(by='f-value')

    return df_sorted

'''
df_sorted = anova_pro(df_waf, 'Prerun1')
'''


#%% 3. Wafer Map

def wafer_map(df_waf, wafer_cols, mode='WIW',
              wafer_radius=150, resolution=300):

    # 1. 데이터 추출
    x = pd.to_numeric(df_waf.iloc[:, 1], errors='coerce').to_numpy()
    y = pd.to_numeric(df_waf.iloc[:, 2], errors='coerce').to_numpy()

    thk_data = df_waf[wafer_cols].apply(
        pd.to_numeric, errors='coerce'
    )

    # 2. WTW 공통 색상 범위 설정
    if mode == 'WTW':
        vmin = np.nanmin(thk_data.to_numpy())
        vmax = np.nanmax(thk_data.to_numpy())

        if vmin == vmax:
            vmin -= 0.5
            vmax += 0.5

    # 3. Subplot 생성 (4행 x 5열)
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    axes = axes.flatten()

    # 4. Wafer별 Heatmap 생성
    for i, wafer_col in enumerate(wafer_cols):

        ax = axes[i]

        thk = thk_data[wafer_col].to_numpy()

        # 결측치 제거
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(thk)

        x_valid = x[valid]
        y_valid = y[valid]
        thk_valid = thk[valid]

        if len(thk_valid) == 0:
            ax.set_title(f'{wafer_col} - No Data')
            ax.axis('off')
            continue

        # 5. WIW / WTW 색상 범위 설정
        if mode == 'WIW':
            wafer_min = np.min(thk_valid)
            wafer_max = np.max(thk_valid)

            if wafer_min == wafer_max:
                wafer_min -= 0.5
                wafer_max += 0.5

            vmin_plot = wafer_min
            vmax_plot = wafer_max

        else:
            vmin_plot = vmin
            vmax_plot = vmax

        # 6. 각 측정 Point를 원형으로 표시
        scatter = ax.scatter(
            x_valid,
            y_valid,
            c=thk_valid,
            cmap='jet',
            vmin=vmin_plot,
            vmax=vmax_plot,
            s=300,
            marker='o',
            edgecolors='white',
            linewidths=0.5
        )

        # 7. Wafer 경계 표시
        wafer_circle = plt.Circle(
            (0, 0),
            wafer_radius,
            fill=False,
            color='black',
            linewidth=1.5
        )

        ax.add_patch(wafer_circle)

        # 8. 그래프 제목
        if mode == 'WIW':
            ax.set_title(
                f'{wafer_col}\n'
                f'Min: {wafer_min:.1f} / Max: {wafer_max:.1f}',
                fontsize=9
            )
        else:
            ax.set_title(wafer_col, fontsize=10)

        ax.set_xlim(-wafer_radius - 5, wafer_radius + 5)
        ax.set_ylim(-wafer_radius - 5, wafer_radius + 5)

        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])

    # 9. 사용하지 않는 Subplot 제거
    for j in range(len(wafer_cols), len(axes)):
        axes[j].axis('off')

    # 10. WTW 공통 Colorbar
    if mode == 'WTW':

        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
        sm.set_array([])

        cbar_ax = fig.add_axes([0.25, 0.92, 0.50, 0.025])

        fig.colorbar(
            sm,
            cax=cbar_ax,
            orientation='horizontal',
            label='Thickness (Å)'
        )

    # 11. 그래프 설정
    fig.suptitle(
        f'Wafer Map - {mode}',
        fontsize=16,
        y=0.98
    )

    fig.subplots_adjust(
        top=0.87,
        bottom=0.05,
        hspace=0.25,
        wspace=0.15
    )

    return fig


#%% 4. FDC Trend

def fdc_trend(df_recipe, wafer_no):

    # 1. 선택한 Wafer 데이터 추출
    df = df_recipe[
        df_recipe.iloc[:, 0].astype(str) == str(wafer_no)
    ].copy()

    if df.empty:
        raise ValueError(f"Wafer {wafer_no} 데이터가 없습니다.")

    # 2. FDC 항목 이름
    fdc_names = [
        'Si2H6 Flow',
        'N2O Flow',
        'TN2 Flow',
        'Pressure',
        'Power',
        'Temperature'
    ]

    # 3. 두께 데이터 컬럼 확인
    # 기존 setpoint_pro()에서 생성한 컬럼명 사용
    if 'waf_cmean' in df_recipe.columns:
        center_col = 'waf_cmean'
        total_col = 'waf_mean'
    else:
        # 컬럼명이 없는 경우 사용자의 설명에 따른 위치
        center_col = df_recipe.columns[13]
        total_col = df_recipe.columns[14]

    # 4. Wafer 정보 추출
    center_thk = pd.to_numeric(
        df[center_col], errors='coerce'
    ).dropna().iloc[0]

    total_thk = pd.to_numeric(
        df[total_col], errors='coerce'
    ).dropna().iloc[0]

    uniformity = pd.to_numeric(
        df.iloc[:, 15], errors='coerce'
    ).dropna().iloc[0]

    # 5. X축 데이터 생성
    x = np.arange(1, len(df) + 1)
    
    # 6. 3 x 2 그래프 생성
    fig, axes = plt.subplots(
        3, 2,
        figsize=(15, 12)
    )

    axes = axes.flatten()

    for i, ax in enumerate(axes):

        # Recipe Setpoint (1~6열)
        setpoint = pd.to_numeric(
            df.iloc[:, i + 1], errors='coerce'
        )

        # Actual FDC (7~12열)
        actual = pd.to_numeric(
            df.iloc[:, i + 7], errors='coerce'
        )

        # Recipe Setpoint: 파란색 꺾은선
        ax.plot(
            x,
            setpoint,
            color='blue',
            linestyle='-',
            linewidth=1.5,
            marker='o',
            markersize=3,
            label='Recipe Setpoint'
        )

        # Actual FDC: 빨간색 꺾은선
        ax.plot(
            x,
            actual,
            color='red',
            linestyle='-',
            linewidth=1.5,
            marker='o',
            markersize=3,
            label='Actual FDC'
        )

        # 그래프 제목
        ax.set_title(
            f'{fdc_names[i]}\n'
            f'Wafer: {wafer_no} | '
            f'Center THK: {center_thk:.2f} Å | '
            f'Total THK: {total_thk:.2f} Å | '
            f'Uniformity: {uniformity:.2f}%',
            fontsize=10
        )

        ax.set_xlabel('Measurement Count')
        ax.set_ylabel(fdc_names[i])

        ax.set_xlim(1, len(df))
        ax.grid(alpha=0.3)
        ax.legend(loc='best', fontsize=8)

    fig.tight_layout()

    return fig

#%% 5. Cpk

def cpk_pro(df_recipe, diff_dict):
    cols = df_recipe.columns
    li_rep = [x for x in cols if 'rep' in x]
    li_flow = [x for x in cols if 'flow' in x]
    
    def calc_cpk(sr_mean, sr_std, sr_count, usl, lsl):
        if pd.isna(sr_std) or sr_std == 0:
            cpu = 0
            cpl = 0
        else:
            cpu = (usl - sr_mean) / (3 * sr_std)
            cpl = (sr_mean - lsl) / (3 * sr_std)
                
        return float(min(cpu, cpl))
    
    result_group = []
    for key_rep, df_rep in df_recipe.groupby(li_rep):
        result_group.append(list(key_rep))
    
    results = []
    for sp_col, act_col in zip(li_rep, li_flow):
        sub = df_recipe[['WaferNo', sp_col, act_col]].dropna()
        sp_col_unique = sub[sp_col].unique()
        
        # 해당 공정 변수의 Tolerance 가져오기
        diff = diff_dict[sp_col]
        
        for col_uniq in sp_col_unique:
            sr_t = sub[sub[sp_col] == col_uniq][act_col]
            sr_wf = sub[sub[sp_col] == col_uniq]['WaferNo']
            
            if len(sr_wf.unique()) == 1:
                wf = sr_wf.to_list()[0]
            else:
                wf = 'multi'
            
            target = col_uniq
            tol = abs(target) * diff
            usl = target + tol
            lsl = target - tol
            
            sr_mean = int(sr_t.mean())
            sr_std = float(f'{sr_t.std(ddof=1):.4f}')
            sr_count = int(sr_t.count())
            
            cpk = calc_cpk(sr_mean, sr_std, sr_count, usl, lsl)
            
            results.append({
                "actual_tag": act_col,
                "target_ref": int(target),
                "WaferNo": wf,
                "lsl": int(lsl),
                "usl": int(usl),
                "mean": sr_mean,
                "std": sr_std,
                "count": sr_count,
                "cpk": float(f'{cpk: .2f}'),
            })
            
    df_cpk = pd.DataFrame(results)
    df_cpk = df_cpk.sort_values(by="cpk", ascending=False)
    
    return df_cpk


#%% 6. OLS

def make_coef_df(results):
    """회귀계수 및 통계량 정리"""
    coef_df = pd.DataFrame({
        "Coefficient": results.params,
        "Std_Error": results.bse,
        "t-value": results.tvalues,
        "p-value": results.pvalues.map(
            lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
        )
    })

    return coef_df


def OLS_pro(df, target):
    """전체 독립변수를 이용한 기본 회귀분석"""

    scaler = StandardScaler()

    y = df[target]
    X = df.drop(['WaferNo', target], axis=1)

    # X 데이터 정규화
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index
    )

    X_final = sm.add_constant(X_scaled)

    model = sm.OLS(y, X_final)
    results = model.fit()

    # 실제값과 예측값 비교
    df_result = pd.DataFrame({
        'Actual_y': y,
        'Predicted_y': results.fittedvalues,
        'diff': (y - results.fittedvalues) / y * 100
    })

    df_result = pd.concat(
        [df_result, df[['WaferNo']], X],
        axis=1
    )

    df_result = df_result.drop_duplicates()
    df_result = df_result.sort_values(by='Actual_y')

    # VIF 다중공선성 확인
    vif_data = pd.DataFrame({
        "feature": X_final.columns,
        "VIF": [
            variance_inflation_factor(X_final.values, i)
            for i in range(len(X_final.columns))
        ]
    })

    vif_data = vif_data[vif_data['feature'] != 'const']
    vif_data = vif_data.sort_values(by='VIF', ascending=True)

    # 회귀분석 결과 정리
    coef_df = make_coef_df(results)

    return results.summary(), df_result, coef_df, vif_data


def OLS_selection(df, target, method):
    """전진 선택법 및 후진 제거법"""

    y = df[target]
    X = df.drop(['WaferNo', target], axis=1)

    # 독립변수 표준화
    scaler = StandardScaler()

    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index
    )

    history = []

    # 선택된 변수로 OLS 수행
    def fit_model(selected_cols):
        X_model = sm.add_constant(
            X_scaled[selected_cols],
            has_constant='add'
        )

        return sm.OLS(y, X_model).fit()

    # --------------------------------
    # 1. 전진 선택법 (Forward Selection)
    # --------------------------------
    if method == 'forward':

        selected = []
        remaining = list(X.columns)

        while remaining:

            candidate_results = []

            # 남은 변수들을 하나씩 추가하여 R² 비교
            for col in remaining:

                candidate_cols = selected + [col]
                results = fit_model(candidate_cols)

                candidate_results.append(
                    (col, results)
                )

            # R²가 가장 높은 변수 선택
            best_col, best_results = max(
                candidate_results,
                key=lambda x: x[1].rsquared
            )

            selected.append(best_col)
            remaining.remove(best_col)

            history.append({
                'label': f"{len(selected)}단계 (+{best_col})",
                'variables': selected.copy(),
                'r2': best_results.rsquared,
                'results': best_results
            })

    # --------------------------------
    # 2. 후진 제거법 (Backward Elimination)
    # --------------------------------
    elif method == 'backward':
    
        selected = list(X.columns)
    
        # 0단계: 전체 변수 모델을 가장 먼저 저장
        results = fit_model(selected)
    
        history.append({
            'label': '0단계 (전체 변수)',
            'variables': selected.copy(),
            'r2': results.rsquared,
            'results': results
        })
    
        step = 1
    
        while len(selected) > 1:
            candidate_results = []
    
            for col in selected:
                candidate_cols = [c for c in selected if c != col]
                results = fit_model(candidate_cols)
                candidate_results.append((col, results))
    
            # R²가 가장 높은 모델을 선택
            removed_col, best_results = max(
                candidate_results,
                key=lambda x: x[1].rsquared
            )
    
            selected.remove(removed_col)
    
            history.append({
                'label': f'{step}단계 (-{removed_col})',
                'variables': selected.copy(),
                'r2': best_results.rsquared,
                'results': best_results
            })
    
            step += 1
            
    return history


#%% 상관계수

def corr_heatmap(df_recipe, var_sel):
    
    # 1. var_sel이 column 이름에 포함된 열 추출
    cols = [col for col in df_recipe.columns if var_sel in col]
    
    # 2. 분석 대상 열 추가
    target_cols = ['waf_mean', 'waf_cmean', 'waf_uniformity']
    cols += target_cols
    
    # 3. 분석 대상 데이터프레임 생성
    df_corr = df_recipe[cols]
    
    # 4. 상관계수 계산
    corr = df_corr.corr()
    
    # 5. 히트맵 시각화
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(
        corr,
        annot=True,       # 상관계수 숫자 표시
        fmt='.2f',        # 소수점 둘째 자리
        cmap='coolwarm',  # 색상
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=ax
    )
    
    ax.set_title(f'{var_sel} Correlation Heatmap')
    plt.tight_layout()
    
    return fig

#%%

def regression_app():

    st.title("다중회귀분석")

    # ==================================================
    # 1. 데이터 업로드
    # ==================================================

    st.subheader("1. 데이터 업로드")

    uploaded_file = st.file_uploader(
        "Excel 파일을 업로드하세요.",
        type=["xlsx", "xls"]
    )

    if uploaded_file is None:
        st.info("분석할 Excel 파일을 업로드하세요.")
        return None

    try:
        df = pd.read_excel(uploaded_file)

    except Exception as e:
        st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")
        return None

    # 파일 변경 여부 확인
    file_key = uploaded_file.name + str(uploaded_file.size)

    if st.session_state.get("reg_file_key") != file_key:

        st.session_state.reg_file_key = file_key
        st.session_state.reg_analysis = None

    st.write(f"데이터 크기: {df.shape[0]}행 × {df.shape[1]}열")

    st.dataframe(df, use_container_width=True)


    # ==================================================
    # 2. 분석 변수 선택
    # ==================================================

    st.divider()
    st.subheader("2. 분석 변수 선택")

    # 수치형 변수만 선택 가능
    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numeric_cols) < 2:
        st.warning("회귀분석을 수행하려면 수치형 변수가 2개 이상 필요합니다.")
        return None

    col1, col2 = st.columns(2)

    with col1:
        y_col = st.selectbox(
            "종속변수 (Y)",
            options=numeric_cols,
            key=f"reg_y_{file_key}"
        )

    with col2:
        x_cols = st.multiselect(
            "독립변수 (X)",
            options=[c for c in numeric_cols if c != y_col],
            key=f"reg_x_{file_key}_{y_col}"
        )


    # ==================================================
    # 3. 회귀분석 실행
    # ==================================================

    if st.button("회귀분석 실행", key=f"reg_run_{file_key}"):

        try:

            if len(x_cols) < 1:
                raise ValueError("독립변수를 1개 이상 선택하세요.")

            # 선택한 변수만 추출
            data = df[[y_col] + x_cols].copy()

            # 결측치 확인 (삭제하지 않음)
            if data.isna().any().any():
                raise ValueError(
                    "선택한 변수에 결측치가 존재합니다. "
                    "결측치를 확인한 후 다시 실행하세요."
                )

            # 무한대 값 확인
            if not np.isfinite(data.to_numpy(dtype=float)).all():
                raise ValueError(
                    "선택한 변수에 무한대 값이 존재합니다."
                )

            # 표본 수 확인
            if len(data) <= len(x_cols) + 1:
                raise ValueError(
                    "분석 표본 수가 부족합니다. "
                    "독립변수 수에 비해 충분한 데이터가 필요합니다."
                )

            X = data[x_cols].astype(float)
            y = data[y_col].astype(float)

            # 상수형 변수 확인
            constant_cols = [
                c for c in x_cols if X[c].nunique() <= 1
            ]

            if constant_cols:
                raise ValueError(
                    f"변화가 없는 독립변수가 있습니다: {constant_cols}"
                )

            if y.nunique() <= 1:
                raise ValueError("종속변수의 값이 모두 동일합니다.")

            # ==================================================
            # 3-1. 다중공선성 분석
            # ==================================================

            X_const = sm.add_constant(X)

            vif_values = []

            if len(x_cols) >= 2:

                for i, col in enumerate(X_const.columns):

                    if col == "const":
                        continue

                    try:
                        vif = variance_inflation_factor(
                            X_const.to_numpy(), i
                        )
                    except Exception:
                        vif = np.inf

                    vif_values.append({
                        "변수": col,
                        "VIF": vif,
                        "Tolerance": 1 / vif if np.isfinite(vif) and vif != 0 else 0
                    })

                vif_df = pd.DataFrame(vif_values)

                def vif_check(vif):

                    if np.isinf(vif):
                        return "완전 다중공선성"

                    elif vif >= 10:
                        return "심각한 다중공선성"

                    elif vif >= 5:
                        return "다중공선성 주의"

                    else:
                        return "양호"

                vif_df["판정"] = vif_df["VIF"].apply(vif_check)

            else:
                vif_df = pd.DataFrame()


            # ==================================================
            # 3-2. 완전 다중공선성 확인
            # ==================================================

            rank_deficient = (
                np.linalg.matrix_rank(X_const.to_numpy())
                < X_const.shape[1]
            )

            if rank_deficient:

                st.session_state.reg_analysis = {
                    "vif_df": vif_df,
                    "x_cols": x_cols,
                    "y_col": y_col,
                    "error": (
                        "독립변수 사이에 완전 다중공선성이 존재합니다. "
                        "일부 변수를 제거한 후 다시 분석하세요."
                    )
                }

            else:

                # ==================================================
                # 3-3. 원본 X 회귀분석
                # ==================================================

                model = sm.OLS(y, X_const).fit()

                # ==================================================
                # 3-4. Min-Max 정규화 X 회귀분석
                # ==================================================

                scaler = MinMaxScaler()

                X_scaled = pd.DataFrame(
                    scaler.fit_transform(X),
                    columns=x_cols,
                    index=X.index
                )

                X_scaled_const = sm.add_constant(X_scaled)

                model_scaled = sm.OLS(
                    y, X_scaled_const
                ).fit()

                # 분석 결과 저장
                st.session_state.reg_analysis = {
                    "model": model,
                    "model_scaled": model_scaled,
                    "data": data,
                    "X": X,
                    "X_scaled": X_scaled,
                    "vif_df": vif_df,
                    "x_cols": x_cols,
                    "y_col": y_col,
                    "error": None
                }

        except Exception as e:

            st.error(f"회귀분석 오류: {e}")
            st.session_state.reg_analysis = None


    # ==================================================
    # 4. 분석 결과 출력
    # ==================================================

    result = st.session_state.get("reg_analysis")

    if result is not None:

        # 결과 영역 폭 조정
        left, main, right = st.columns([1, 5, 1])

        with main:

            st.divider()

            # ==================================================
            # 4-1. 다중공선성 분석
            # ==================================================

            st.subheader("3. 다중공선성 분석 (VIF)")

            if len(result["x_cols"]) < 2:

                st.info(
                    "다중공선성은 독립변수가 2개 이상일 때 "
                    "확인할 수 있습니다."
                )

            else:

                vif_df = result["vif_df"]

                st.dataframe(
                    vif_df.round(4),
                    use_container_width=False,
                    hide_index=True
                )

                st.caption(
                    "VIF < 5: 양호 | "
                    "5 ≤ VIF < 10: 주의 | "
                    "VIF ≥ 10: 심각한 다중공선성"
                )

            # 완전 다중공선성으로 분석이 중단된 경우
            if result["error"] is not None:

                st.error(result["error"])

                return result


            # ==================================================
            # 4-2. 회귀모델 식 생성 함수
            # ==================================================


            def make_equation(model, x_cols):
            
                params = model.params
                intercept = params["const"]
            
                equation = (
                    r"{\color{black}{\hat{Y}}} = "
                    + rf"{{\color{{blue}}{{{intercept:.6g}}}}}"
                )
            
                for i, col in enumerate(x_cols, start=1):
            
                    coef = params[col]
            
                    if coef >= 0:
                        sign = "+"
                    else:
                        sign = "-"
            
                    equation += (
                        r"\;{\color{black}{"
                        + sign
                        + r"}}\;"
                        + rf"{{\color{{blue}}{{{abs(coef):.6g}}}}}"
                        + rf"\;{{\color{{black}}{{x_{{{i}}}}}}}"
                    )
            
                return equation

            # ==================================================
            # 4-3. 회귀분석 결과 출력 함수
            # ==================================================

            def show_regression_result(model, x_cols, title):

                st.divider()
                st.subheader(title)

                # 주요 통계량
                col1, col2, col3, col4 = st.columns(4)

                col1.metric("R²", f"{model.rsquared:.4f}")
                col2.metric("수정 R²", f"{model.rsquared_adj:.4f}")
                col3.metric("F-statistic", f"{model.fvalue:.4g}")

                f_pvalue = (
                    "< 0.0001"
                    if model.f_pvalue < 0.0001
                    else f"{model.f_pvalue:.4g}"
                )

                col4.metric("Prob (F-statistic)", f_pvalue)


                # 회귀계수 및 p-value
                st.markdown("**① 회귀계수 및 유의확률**")

                coef_df = pd.DataFrame({
                    "회귀계수": model.params,
                    "표준오차": model.bse,
                    "t-value": model.tvalues,
                    "p-value": model.pvalues
                })

                # p-value 표시 형식
                coef_df["p-value"] = coef_df["p-value"].apply(
                    lambda p: (
                        "< 0.0001"
                        if p < 0.0001
                        else f"{p:.4g}"
                    )
                )

                st.dataframe(
                    coef_df.round(6),
                    use_container_width=False
                )


                # 회귀모델 식
                st.markdown("**② 회귀모델 식**")

                equation = make_equation(model, x_cols)

                st.latex(equation)


                # 변수 설명
                st.markdown("**③ 변수 설명**")

                st.write(f"- Y = {result['y_col']}")

                for i, col in enumerate(x_cols, start=1):
                    st.write(f"- x{i} = {col}")


            # ==================================================
            # 4-4. 원본 X 회귀분석
            # ==================================================

            show_regression_result(
                result["model"],
                result["x_cols"],
                "4. 원본 독립변수 회귀분석"
            )


            # ==================================================
            # 4-5. Min-Max 정규화 X 회귀분석
            # ==================================================

            st.divider()

            st.subheader("5. Min-Max 정규화")

            st.write(
                "독립변수 X를 다음 식에 따라 0~1 범위로 변환했습니다."
            )

            st.latex(
                r"X_{scaled} = "
                r"\frac{X-X_{min}}{X_{max}-X_{min}}"
            )

            show_regression_result(
                result["model_scaled"],
                result["x_cols"],
                "6. Min-Max 정규화 독립변수 회귀분석"
            )

    return st.session_state.get("reg_analysis")
