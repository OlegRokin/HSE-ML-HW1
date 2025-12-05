import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pickle
import phik

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, TargetEncoder, OneHotEncoder, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error as MSE

from typing import Optional


@st.cache_resource
def load_model() -> tuple[LinearRegression, list[str], TargetEncoder, OneHotEncoder, PolynomialFeatures, StandardScaler]:
    with open('model.pkl', 'rb') as f:
        artifact = pickle.load(f)
    
    model = artifact['model']
    features_names = artifact['feature_names']
    tgt_enc = artifact['tgt_enc']
    one_hot_enc = artifact['one_hot_enc']
    poly = artifact['poly']
    scaler = artifact['scaler']

    return model, features_names, tgt_enc, one_hot_enc, poly, scaler

@st.cache_data
def load_train_dataframe() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df_train = pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv')
    df_train = df_train.drop_duplicates(
        subset=df_train.drop(columns='selling_price').columns,
        keep='first')
    df_train = df_train.reset_index(drop=True)

    unravel_features(df_train)
    train_valid_ids = fill_missing_vals(df_train)
    df_train[['engine', 'seats']] = df_train[['engine', 'seats']].astype(np.int32)

    return df_train, train_valid_ids

@st.cache_data
def plot_distributions() -> None:
    with st.expander('Распределения числовых признаков', expanded=True):
        tab1, tab2 = st.tabs(['Гистограммы', 'Whisker-боксы'])

        with tab1:
            fig, axs = plt.subplots(3, 3, figsize=(10, 8))
            for i, column in enumerate(df_train.select_dtypes(exclude='object').columns):
                sns.histplot(data=df_train[column], ax=axs[i//3,i%3])
                axs[i//3,i%3].set_ylabel('')
            plt.tight_layout()
            st.pyplot(fig)

        with tab2:
            fig, axs = plt.subplots(3, 3, figsize=(10, 8))
            for i, column in enumerate(df_train.select_dtypes(exclude='object').columns):
                sns.boxplot(x=df_train[column], ax=axs[i//3,i%3])
            plt.tight_layout()
            st.pyplot(fig)

@st.cache_data
def plot_pairplot() -> None:
    with st.expander('Диаграммы рассеяний числовых признаков', expanded=True):
        pplot = sns.pairplot(df_train)
        st.pyplot(pplot.figure)

@st.cache_data
def plot_corr_matrices() -> None:
    with st.expander('Матрицы корреляций', expanded=True):
        tab1, tab2, tab3 = st.tabs([
            'Pearson (числовые признаки)',
            'Spearman (числовые признаки)',
            'Phik'
        ])
        
        with tab1:
            fig, ax = plt.subplots()
            pearson_corr = df_train.corr(method='pearson', numeric_only=True)
            pearson_heatmap = sns.heatmap(pearson_corr, annot=True, cmap='bwr', vmin=-1.0, vmax=1.0, fmt='.2f', ax=ax)
            pearson_heatmap.set_xticklabels(pearson_heatmap.get_xticklabels(), rotation=45, ha='right')
            st.pyplot(fig)

        with tab2:
            fig, ax = plt.subplots()
            spearman_corr = df_train.corr(method='spearman', numeric_only=True)
            spearman_heatmap = sns.heatmap(spearman_corr, annot=True, cmap='bwr', vmin=-1.0, vmax=1.0, fmt='.2f', ax=ax)
            spearman_heatmap.set_xticklabels(spearman_heatmap.get_xticklabels(), rotation=45, ha='right')
            st.pyplot(fig)

        with tab3:
            fig, ax = plt.subplots()
            interval_cols = ['year', 'selling_price', 'km_driven', 'mileage', 'engine', 
                             'max_power', 'torque', 'seats', 'max_torque_rpm']
            ph = df_train.phik_matrix(interval_cols=interval_cols, bins=100)
            phik_heatmap = sns.heatmap(ph, annot=True, cmap='Reds', vmin=0.0, vmax=1.0, fmt='.2f', annot_kws={'size': 7}, ax=ax)
            phik_heatmap.set_xticklabels(phik_heatmap.get_xticklabels(), rotation=45, ha='right')
            st.pyplot(fig)

def plot_weights() -> None:
    fig = px.bar(model_weigths.sort_values(by='abs(weight)'), x='weight', y='feature', height=1200)
    with st.container(border=True):
        st.text('Веса модели, отсортированные в порядке убывания значений их модулей:')
        st.plotly_chart(fig)

def unravel_features(df: pd.DataFrame) -> None:
    df['name'] = df['name'].apply(lambda x: x.split()[0])

    if df['mileage'].dtype == np.object_:
        multipliers = {'Diesel': 1.0, 'Petrol': 1.0, 'LPG': 0.53, 'CNG': 0.44}
        mileage_lambda = lambda x: multipliers[x['fuel']] * float(x['mileage'].split()[0]) if isinstance(x['mileage'], str) else np.nan
        df['mileage'] = df.apply(mileage_lambda, axis=1)

    if df['engine'].dtype == np.object_:
        engine_lambda = lambda x: float(x.split()[0]) if isinstance(x, str) else np.nan
        df['engine'] = df['engine'].apply(engine_lambda)

    if df['max_power'].dtype == np.object_:
        max_power_lambda = lambda x: float(xlist[0]) if (isinstance(x, str) and len(xlist := x.split()) > 1) else np.nan
        df['max_power'] = df['max_power'].apply(max_power_lambda)

    if df['torque'].dtype == np.object_:
        if 'max_torque_rpm' not in df.columns:
            df[['torque', 'max_torque_rpm']] = pd.DataFrame(df['torque'].apply(unpair_torque).to_list(), index=df.index)

def unpair_torque(x: str) -> tuple[np.floating, np.floating]:
        if pd.isna(x):
            return np.nan, np.nan
        
        x = x.lower().replace(',', '')
        digits = '0123456789.'
        nums = ''.join(
            (x[i] if (x[i-1] in digits or i == 0) else ' ' + x[i])
            for i in range(len(x)) if x[i] in digits
            ).split()
        nums = [float(nums[i]) for i in range(len(nums) - 1, -1, -1)]
        
        rpm = np.nan
        has_nm, has_kgm = 'nm' in x, 'kgm' in x
        has_rpm_interval = ('-' in x and '+/-' not in x) or '~' in x
        
        if has_nm:            
            val = nums.pop()
        if nums and has_kgm:
            if not has_nm:
                val = nums.pop() * 9.81
            else:
                _ = nums.pop()
        if not has_nm and not has_kgm:
            val = nums.pop()
            if len(nums) >= 2 and not has_rpm_interval:
                _ = nums.pop()
        if nums:
            if has_rpm_interval:
                rpm = (nums.pop() + nums.pop()) / 2.0
            else:
                rpm = nums.pop()
        
        return val, rpm

def fill_missing_vals(
        df: pd.DataFrame,
        df_train: Optional[pd.DataFrame] = None,
        train_valid_ids: Optional[dict[str, np.ndarray]] = None
    ) -> dict[str, np.ndarray]:
    fill_ids = {}

    fill_ids['seats'] = fill_with_median(
        df, 'seats', df_train,
        train_valid_ids=train_valid_ids['seats'] if train_valid_ids else None)

    features_group_columns = {
        'mileage': ['fuel'],
        'engine': ['fuel', 'transmission'],
        'torque': ['fuel'],
        'max_power': ['transmission'],
        'max_torque_rpm': ['fuel']
    }
    for feature, group_columns in features_group_columns.items():
        fill_ids[feature] = fill_with_median(
            df, feature, df_train,
            train_valid_ids=train_valid_ids[feature] if train_valid_ids else None,
            group_columns=group_columns)

    total_ids = df.index.to_numpy()
    valid_ids = {key: np.delete(total_ids, np.searchsorted(total_ids, ids)) for key, ids in fill_ids.items()}
    return valid_ids

def fill_with_median(
        df: pd.DataFrame,
        column: str,
        df_train: Optional[pd.DataFrame],
        train_valid_ids: Optional[np.ndarray] = None,
        fill_ids: Optional[np.ndarray] = None,
        group_columns: Optional[list[str]] = None
    ) -> np.ndarray:
    fill_ids = fill_ids if fill_ids is not None else df[df[column].isna()].index.to_numpy()
    
    df_train = df_train if df_train is not None else df
    train_valid_ids = train_valid_ids if train_valid_ids is not None else df_train.index.to_numpy()
    if group_columns:
        medians = df_train.iloc[train_valid_ids].groupby(group_columns)[column].median().to_dict()
        medians: dict[tuple[str], float] = {
            (key if isinstance(key, tuple) else (key,)): val
            for key, val in medians.items()}
    median = df_train.iloc[train_valid_ids][column].median()
    
    fill_lambda = lambda x: median if not group_columns else medians.get(tuple(x[group_columns]), median)
    dtype = df[column].dtype
    df.loc[fill_ids, column] = df.loc[fill_ids].apply(fill_lambda, axis=1).astype(dtype)

    return fill_ids

def perform_transformations(df: pd.DataFrame, valid_ids: dict[str, np.ndarray]) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    y_true = None
    if 'selling_price' in df.columns:
        y_true = pd.DataFrame({'true_selling_price': df['selling_price']}, index=df.index)
        df = df.drop(columns='selling_price')

    X = df.copy()
    X = X.drop(columns='name')
    X['name'] = tgt_enc.transform(df[['name']])
    
    cat_names = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
    cat_names_new = one_hot_enc.get_feature_names_out()
    X[cat_names_new] = one_hot_enc.transform(X[cat_names])
    X = X.drop(columns=cat_names)

    dummy_features = ['mileage', 'engine', 'max_power', 'torque', 'seats', 'max_torque_rpm']
    for feature in dummy_features:
        X[f'{feature}_dummy'] = 1.0
        X.loc[valid_ids[feature], f'{feature}_dummy'] = 0.0
    
    X['km_driven'] = np.clip(X['km_driven'], 1, None)
    X['log_km_driven'] = np.log10(X['km_driven'])
    X = X.drop(columns='km_driven')

    numeric_features = ['log_km_driven', 'year', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'name']
    poly_names = poly.get_feature_names_out()[len(numeric_features):]
    X[poly_names] = poly.transform(X[numeric_features])[:,len(numeric_features):]

    return X, y_true

def inference_with_manual_input() -> None:
    descriptions = {
        'name':             'Название бренда:',
        'year':             'Год приобретения:',
        'km_driven':        'Пробег в километрах:',
        'fuel':             'Вид топлива:',
        'seller_type':      'Тип продавца:',
        'transmission':     'Трансмиссия:',
        'owner':            'Владелец по счёту:',
        'mileage':          'Количество километров на единицу литра топлива (kmpl):',
        'engine':           'Объём двигателя в кубических сантиметрах (CC):',
        'max_power':        'Максимальная мощность двигателя в лошадиных силах (bhp):',
        'torque':           'Крутящий момент двигателя в ньютон-метрах (Nm):',
        'max_torque_rpm':   'Обороты двигателя в минуту (rpm) для достижения максимального крутящего момента:',
        'seats':            'Количество мест:'
    }

    input_data = {}

    for feature in descriptions.keys():
        if feature in optional_features:
            # состояния `disabled` для `st.selectbox` и `st.number_input` будут регулироваться через `st.session_state`
            if f'{feature}_skip' not in st.session_state:
                st.session_state[f'{feature}_skip'] = False

        with st.container(border=True):
            if feature in categorial_features_vals:
                input_data[feature] = st.selectbox(
                    descriptions[feature], options=categorial_features_vals[feature],
                    disabled=st.session_state.get(f'{feature}_skip', False))
            else:
                input_data[feature] = st.number_input(
                    descriptions[feature], *numeric_features_minmax[feature],
                    value=df_train[[feature]].median().astype(df_train[feature].dtype).item(),
                    disabled=st.session_state.get(f'{feature}_skip', False))
            
            if feature in optional_features:
                st.checkbox(f'пропустить ввод', value=st.session_state[f'{feature}_skip'], key=f'{feature}_skip')
                input_data[feature] = input_data[feature] if not st.session_state[f'{feature}_skip'] else None

    submitted = st.button('Предсказать')
    
    if submitted:
        df = pd.DataFrame({key: value for key, value in input_data.items()}, index=[0])
        with st.expander('Сформированные данные', expanded=True):
            st.dataframe(df, hide_index=True)

        test_valid_ids = fill_missing_vals(df, df_train=df_train, train_valid_ids=train_valid_ids)

        X, _ = perform_transformations(df, test_valid_ids)

        X_scaled = scaler.transform(X)
        with st.expander('Обработанные признаки, готовые к прямой подаче на вход модели', expanded=False):
            st.dataframe(pd.DataFrame(X_scaled, columns=X.columns), hide_index=True)

        y_pred = 10 ** model.predict(X_scaled)[0]
        
        with st.expander('Результат предсказания модели', expanded=True):
            st.metric('Prediction:', f'{y_pred:.2f}')

def inference_with_csv() -> None:
    data_format = pd.DataFrame(
        {
            'name':             [False,     'str',         "'Maruti' / 'Maruti Swift Dzire VDI'"],
            'year':             [False,     'int',         "2014"                               ],
            'selling_price':    [True,      'int',         "450000"                             ],
            'km_driven':        [False,     'int',         "145500"                             ],
            'fuel':             [False,     'str',         "'Diesel'"                           ],
            'seller_type':      [False,     'str',         "'Individual'"                       ],
            'transmission':     [False,     'str',         "'Manual'"                           ],
            'owner':            [False,     'str',         "'First Owner'"                      ],
            'mileage':          [True,      'float / str', "23.4 / '23.4 kmpl'"                 ],
            'engine':           [True,      'int / str',   "1248 / '1248 CC'"                   ],
            'max_power':        [True,      'float / str', "74 / '74 bhp'"                      ],
            'torque':           [True,      'float / str', "190 / '190Nm@ 2000rpm'"             ],
            'max_torque_rpm':   [True,      'float',       "2000"                               ],
            'seats':            [True,      'int',         "5"                                  ]
        },
        index=['optional', 'dtype', 'examples']
    )

    with st.container(border=True):
        dataset = st.file_uploader('Загрузите свои данные')

        st.markdown('Если в датасете присутствует столбец `selling_price`,'
                    ' он будет использоваться для сравнения со значениями, предсказанными моделью.')

        with st.expander('Допустимые форматы данных для загрузки'):
            st.dataframe(data_format)
    
    common_message = 'Смотрите "Допустимые форматы данных для загрузки".'

    if dataset:
        df = pd.read_csv(dataset)

        required_columns = set(data_format.keys())
        required_columns.remove('max_torque_rpm')
        if required_columns - set(df.columns.to_list()):        # в принципе лишние столбцы разрешены, они просто должны игнорироваться
            st.error('В датасете не оказалось нужных колонок. ' + common_message)
            return

        with st.expander('Загруженные данные', expanded=True):
            st.dataframe(df)

        for column in df.columns:
            if column not in optional_features and df[column].isna().sum() > 0:
                st.error(f'В столбце "{column}" оказались пропуски. ' + common_message)
                return

        try:
            unravel_features(df)
        except ValueError:
            st.error('Формат данных оказался недопустимым. ' + common_message)
            return

        if 'max_torque_rpm' not in df.columns:
            st.error('В датасете не оказалось данных для заполнения столбца "max_torque_rpm".'
                     ' Они должны либо содержаться в столбце "torque", если этот столбец имеет строковый тип,'
                     ' либо они должны иметь собственный столбец "max_torque_rpm" числового типа.'
                     ' Сейчас столбец "max_torque_rpm" заполняется пропусками.')
            df['max_torque_rpm'] = np.nan
        
        test_valid_ids = fill_missing_vals(df, df_train=df_train, train_valid_ids=train_valid_ids)
        df[['engine', 'seats']] = df[['engine', 'seats']].astype(np.int32)

        for column, vals in categorial_features_vals.items():
            if column == 'name': continue
            if set(df[column]) - set(vals):
                st.error(f'В категориальном столбце "{column}" присутвуют недопустимые значения. Допустимые значения: {vals}.')
                return
            
        for column, (minval, maxval) in numeric_features_minmax.items():
            if (minval and df[column].min() < minval) or (maxval and df[column].max() > maxval):
                st.error(f'В числовом столбце "{column}" присутвуют недопустимые значения.'
                         f' Допустимые значения: [{minval if minval else "-inf"}, {maxval + "]" if maxval else "inf)"}.')
                return

        df = df[list(data_format.keys())]
        with st.expander('Данные после первичной обработки', expanded=False):
            st.dataframe(df)

        X, y_true = perform_transformations(df, test_valid_ids)
        X = X[features_names]       # приводим столбцы в X нужный порядок

        X_scaled = scaler.transform(X)
        with st.expander('Обработанные признаки для подачи на вход модели', expanded=False):
            st.dataframe(pd.DataFrame(X_scaled, columns=X.columns, index=X.index))

        y_pred = 10 ** model.predict(X_scaled)
        y_df = pd.DataFrame({'predicted_selling_price': y_pred}, index=X.index)
        if y_true is not None:
            y_df = pd.concat([y_true, y_df], axis=1)
        
        with st.expander('Результаты предсказания модели', expanded=True):
            st.dataframe(y_df)
        
            if y_true is not None:
                if y_true['true_selling_price'].unique().size > 1:
                    st.metric(r'$R^2$', f'{r2_score(y_true, y_pred):.3f}')
                st.metric(r'$\log_{10}\mathrm{MSE}$', f'{np.log10(MSE(y_true, y_pred)):.3f}')


model, features_names, tgt_enc, one_hot_enc, poly, scaler = load_model()
model_weigths = pd.DataFrame({'feature': features_names, 'weight': model.coef_, 'abs(weight)': np.abs(model.coef_)})

df_train, train_valid_ids = load_train_dataframe()

categorial_features_vals = {
    'name':             np.sort(df_train['name'].unique()),
    'fuel':             df_train['fuel'].unique(),
    'seller_type':      df_train['seller_type'].unique(),
    'transmission':     df_train['transmission'].unique(),
    'owner':            df_train['owner'].unique(),
    'seats':            np.sort(df_train['seats'].unique())
}

numeric_features_minmax = {
    'year':             (1885,  None),
    'km_driven':        (1,     None),
    'mileage':          (0.0,   None),
    'engine':           (0,     None),
    'max_power':        (0.0,   None),
    'torque':           (0.0,   None),
    'max_torque_rpm':   (0.0,   None)
}

optional_features = {'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats'}


def main():
    st.header('Machine Learning HW1')
    st.subheader('Regression With Inference (PRO)')

    tabs = ['Веса модели', 'Инференс модели', 'EDA']
    whitespace = 20
    tab1, tab2, tab3 = st.tabs([s.center(whitespace, '\u2001') for s in tabs])

    with tab1:
        st.markdown('**Здесь можно просмотреть веса/коэффициенты полученной модели линейной регрессии (`sklearn.linear_model.LinearRegression`)'
                    ' для сформированных признаков.**')

        st.dataframe(model_weigths[['feature', 'weight']])
        plot_weights()

    with tab2:
        st.markdown('**Здесь можно выполнить инференс модели: либо путём ручного ввода данных,'
                    ' либо путём загрузки данных из `.csv`-файла.**')
        
        tab21, tab22 = st.tabs(['Ручной ввод данных', 'Загрузка данных из csv'])

        with tab21:
            inference_with_manual_input()

        with tab22:
            inference_with_csv()

    with tab3:
        st.markdown('**Здесь приведены ключевые этапы разведочного анализа (EDA) датасета,'
                    ' используемого для обучения полученной модели.**')
        
        with st.expander('Обучающий датасет', expanded=True):
            st.dataframe(df_train)

        with st.expander('Описания признаков', expanded=True):
            st.text('Числовые признаки:')
            st.dataframe(df_train.describe())

            st.text('Категориальные признаки:')
            st.dataframe(df_train.describe(include='object'))

        plot_distributions()

        plot_pairplot()

        plot_corr_matrices()

if __name__ == '__main__':
    main()
