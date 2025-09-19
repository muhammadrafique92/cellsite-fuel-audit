import pandas as pd
from math import radians, cos, sin, asin, sqrt

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return 2 * R * asin(sqrt(a))

def load_data(fuel_sites_csv='sample_data/fuel_sites.csv', gps_csv='sample_data/vehicle_gps_logs.csv', alarms_csv='sample_data/alarm_logs.csv'):
    fuel_sites = pd.read_csv(fuel_sites_csv, parse_dates=['last_fuel_fill_date','fueling_date'])
    gps = pd.read_csv(gps_csv, parse_dates=['timestamp'])
    try:
        alarms = pd.read_csv(alarms_csv, parse_dates=['timestamp']) if alarms_csv else pd.DataFrame()
    except Exception:
        alarms = pd.DataFrame()
    return fuel_sites, gps, alarms

def snap_and_aggregate(fuel_sites, gps, radius_m=100):
    def snap_point(row, sites_df, max_m=100):
        lat, lon = row['latitude'], row['longitude']
        dists = sites_df.apply(lambda s: haversine(lat, lon, s['latitude'], s['longitude']), axis=1)
        idx = dists.idxmin()
        if dists.loc[idx] <= max_m:
            return sites_df.loc[idx, 'site_id']
        return None

    gps = gps.dropna(subset=['latitude','longitude']).copy()
    gps['snapped_site'] = gps.apply(lambda r: snap_point(r, fuel_sites, radius_m), axis=1)
    gps['date'] = gps['timestamp'].dt.date

    visits = gps.dropna(subset=['snapped_site']).groupby(['vehicle_id','snapped_site','date']).agg(
        points_count=('timestamp','count'),
        first_time=('timestamp','min'),
        last_time=('timestamp','max'),
        mean_lat=('latitude','mean'),
        mean_lon=('longitude','mean')
    ).reset_index().rename(columns={'snapped_site':'site_id'})

    return gps, visits

def verify_fuel_entries(fuel_sites, gps, visits, radius_m=100):
    results = []
    for _, row in fuel_sites.iterrows():
        site_id = row['site_id']
        v_id = row['vehicle_id']
        fueling_date = pd.to_datetime(row['fueling_date']).date() if not pd.isna(row['fueling_date']) else None

        visited = False
        min_distance = None
        if fueling_date is not None:
            candidate_logs = gps[(gps['vehicle_id']==v_id) & (gps['date']==fueling_date)]
            if not candidate_logs.empty:
                distances = candidate_logs.apply(lambda r: haversine(r['latitude'], r['longitude'], row['latitude'], row['longitude']), axis=1)
                min_distance = distances.min()
                visited = min_distance <= radius_m

        results.append({
            'site_id': site_id,
            'vehicle_id': v_id,
            'fueling_date': str(fueling_date),
            'liters_fueled': row.get('liters_fueled',''),
            'visit_found': bool(visited),
            'min_distance_m': None if pd.isna(min_distance) else float(min_distance)
        })
    return results

if __name__ == '__main__':
    print('data_pipeline: import load_data, snap_and_aggregate, verify_fuel_entries')