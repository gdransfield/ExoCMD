from astroquery.simbad import Simbad
from astropy import coordinates as coords
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive as nea
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import figure
from matplotlib.collections import LineCollection
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import warnings
import astropy as ap
import glob
import pandas as pd
from difflib import SequenceMatcher
warnings.filterwarnings("ignore", category=RuntimeWarning)

def find_stellar_mag(fname, outname, btype):
    output = {}
    output.setdefault('Stellar Name', [])
    output.setdefault('J mag', [])
    output.setdefault('H mag', [])
    output.setdefault('K mag', [])

    for pname in glob.glob(fname + "/*"):
        pname = pname.replace(fname, '')
        backslash = pname[0]
        pname = pname.replace(backslash, '')
        pname = pname.replace('_', ' ')
        sname = nea.query_object(pname, table = "pscomppars", select = 'hostname')[0][0]
        dist = find_distance(pname, btype)[0]
        result = Simbad.query_object(sname)[0]
        output['Stellar Name'].append(result['matched_id'])
        output['J mag'].append(app_to_abs(float(result['J']), dist))
        output['H mag'].append(app_to_abs(float(result['H']), dist))
        output['K mag'].append(app_to_abs(float(result['K']), dist))

    df = pd.DataFrame(output)
    df.to_csv('depth to mag output/stellar mags/' + outname + '.csv')

def gaussian(mean, sd, xrange):
    return np.random.normal(loc = mean, scale = sd, size = xrange)

def find_distance(pname, btype):
    if btype == 'planet':
        vals = nea.query_object(pname, table = 'pscomppars', select = 'sy_dist, sy_disterr1, sy_disterr2')[0]
        dist = str(vals[0])
        posderr = float(vals[1])
        negderr = float(vals[2])
        dist = dist.replace(' pc', '')
        dist = float(dist)
    elif btype == 'stellar':
        result = Simbad.query_object(pname)[0]
        dist = float(result['mesdistance.dist'])
        posderr = float(result['mesdistance.plus_err'])
        negderr = np.abs(float(result['mesdistance.minus_err']))
    return dist, posderr, negderr

def app_to_abs(app, dist):
    return app - 5*np.log10(dist) + 5
    
def pdepth_to_absmag(pname, pdepth, dtype, m_s, btype):
    if dtype == 'depth':
        depth = pdepth/100
        app = -2.5*np.log10(depth) + m_s
    elif dtype == 'irradiance':
        depth = pdepth/3.61e-11
        app = -2.5*np.log10(depth)
    elif dtype == 'relative flux':
        depth = pdepth
        app = -2.5*np.log10(depth) + 12.2
    else:
        print('not a valid data type')
    if pname == 'solar spectra adjusted':
        dist = 4.848e-6
    else:
        dist = find_distance(pname, btype)[0]
    return app_to_abs(app, dist)

def dta_err_prop(depth, derr, dist, Derr):
    a = (-2.5/(depth*np.log(10)))*derr
    b = np.sqrt(((1*a)**2 + ((-5/(dist*np.log(10)))*Derr)**2))
    return b

def calculations(Bands, Fname, interval, outfilename1, outfilename2, dtype, btype):
    Simbad.server = "simbad.harvard.edu"
    Simbad.add_votable_fields('J', 'H', 'K', 'mesdistance')
    if btype == 'planet':
        find_stellar_mag(Fname, outfilename2, btype)
        sdf = pd.read_csv('depth to mag output/stellar mags/' + outfilename2 + '.csv')
        sname = np.array(sdf['Stellar Name'])
        sJ = np.array(sdf['J mag'])
        sH = np.array(sdf['H mag'])
        sK = np.array(sdf['K mag'])
    output = {}
    output.setdefault('Planet Name', [])
    if dtype == 'irradiance':
        flux_name = 'Irradiance(W/m2/nm)'
        perr_name = 'Positive Depth Error'
        nerr_name = 'Positive Depth Error'
    elif dtype == 'depth':
        flux_name = 'Depth(%)'
        perr_name = 'Positive Depth Error'
        nerr_name = 'Negative Depth Error'
    elif dtype == 'relative flux':
        flux_name = 'flux (relative)'
        perr_name = 'pfluxerr'
        nerr_name = 'nfluxerr'
    for j, fname in enumerate(glob.glob(Fname + '/*')):
        pname = fname.replace(Fname, '')
        slash = pname[0]
        pname = pname.replace(slash, '')
        pname = pname.replace('.csv', '')
        output['Planet Name'].append(pname)
        pname = pname.replace('_', ' ')
        d = find_distance(pname, btype)
        dist = d[0]
        pderr = d[1]
        nderr = np.abs(d[2])
        if btype == 'planet':
            check = SequenceMatcher(None, sname[j], pname).ratio()
            if check > 0.7:
                mJ = sJ[j]
                mH = sH[j]
                mK = sK[j]
                sbands = [mJ, mH, mK]
            else:
                sbands = [np.nan, np.nan, np.nan]
                print('planets and stars not in correct order')
        elif btype == 'stellar':
            sbands = [0, 0, 0]
        for i, b in enumerate(Bands):
            output.setdefault(str(b) + 'mag', [])
            output.setdefault(str(b) + 'mag_pos_err', [])
            output.setdefault(str(b) + 'mag_neg_err', [])
            df = pd.read_csv(fname)
            Wavelength = np.array(df['Wavelength(microns)'])
            Depth = np.array(df[flux_name])
            PDerr = np.array(df[perr_name])
            NDerr = np.array(df[nerr_name])
            Wrange = []
            Drange = []
            PDErange = []
            NDErange = []
            for n, w in enumerate(Wavelength):
                if (b - interval[i]) <= w <= (b + interval[i]):
                    Wrange.append(w)
                    Drange.append(Depth[n])
                    PDErange.append(PDerr[n])
                    NDErange.append(NDerr[n])
                else:
                    continue
            Wrange = np.array(Wrange)
            Drange = np.array(Drange)
            PDErange = np.array(PDErange)
            NDErange = np.array(NDErange)
            if len(Drange) == 0:
                absmag = np.nan
                pamerr = np.nan
                namerr = np.nan
                output[str(b) + 'mag'].append(absmag)
                output[str(b) + 'mag_pos_err'].append(pamerr)
                output[str(b) + 'mag_neg_err'].append(namerr)
                continue
            elif len(Drange) == 1:
                absmag = pdepth_to_absmag(pname, Drange, dtype, sbands[i], btype)
                pamerr = np.abs(dta_err_prop(Drange, PDErange, dist, pderr))
                namerr = np.abs(dta_err_prop(Drange, NDErange, dist, nderr))
                output[str(b) + 'mag'].append(float(absmag))
                output[str(b) + 'mag_pos_err'].append(float(pamerr))
                output[str(b) + 'mag_neg_err'].append(float(namerr))
                continue
            else:
                Err = (PDErange + NDErange)/2
                Sample_Depth = np.array([])
                baseline = Wrange[1] - Wrange[0]
                for n, d in enumerate(Drange):
                    if n > 0:
                        diff = Wrange[n] - Wrange[n - 1]
                        xrange = int(np.round((np.abs(diff)/np.abs(baseline))*101))
                    else:
                        diff = Wrange[n] - Wrange[n + 1]
                        xrange = int(np.round((np.abs(diff)/np.abs(baseline))*101))
                    sample_depth = gaussian(d, Err[n], xrange)
                    sample_depth[sample_depth < 0] = 0
                    Sample_Depth = np.concatenate((Sample_Depth, sample_depth))
                IntDepth = np.mean(Sample_Depth)
                IDerr = np.std(Sample_Depth)/np.sqrt(len(Sample_Depth))
                absmag = pdepth_to_absmag(pname, IntDepth, dtype, sbands[i], btype)
                pamerr = np.abs(dta_err_prop(IntDepth, IDerr, dist, pderr))
                namerr = pamerr
                output[str(b) + 'mag'].append(absmag)
                output[str(b) + 'mag_pos_err'].append(pamerr)
                output[str(b) + 'mag_neg_err'].append(namerr)
    df2 = pd.DataFrame(output)
    df2.to_csv('depth to mag output/' + btype + ' mags/' + outfilename1 + '.csv', index = False)