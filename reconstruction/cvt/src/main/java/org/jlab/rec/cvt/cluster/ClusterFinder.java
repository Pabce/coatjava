package org.jlab.rec.cvt.cluster;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import org.jlab.rec.cvt.hit.Hit;

/**
 *
 *
 *
 */
public class ClusterFinder {

    public ClusterFinder() {

    }
    
    private static final int MAX_STRIP = 1200;
    private static final Comparator<Hit> MODULE_STRIP_ORDER = Comparator
            .comparingInt(Hit::getSector)
            .thenComparingInt(Hit::getLayer)
            .thenComparingInt(hit -> hit.getStrip().getStrip());

    public ArrayList<Cluster> findClusters(List<Hit> inputHits) {
        ArrayList<Hit> validHits = new ArrayList<>(inputHits.size());
        for (Hit hit : inputHits) {
            int strip = hit.getStrip().getStrip();
            int status = hit.getStrip().getStatus();
            if (strip != -1 && !(status > 0 && status < 5)
                    && strip > 0 && strip < MAX_STRIP) {
                validHits.add(hit);
            }
        }

        // The dense implementation scanned all 129,600 strip slots for each
        // detector and event. Sort only the sparse valid hits into the same
        // sector/layer/strip order. List.sort is stable, so retaining the last
        // duplicate reproduces the dense arrays overwrite semantics.
        validHits.sort(MODULE_STRIP_ORDER);
        ArrayList<Hit> orderedHits = new ArrayList<>(validHits.size());
        for (Hit hit : validHits) {
            int lastIndex = orderedHits.size() - 1;
            if (lastIndex >= 0 && sameModuleStrip(orderedHits.get(lastIndex), hit)) {
                orderedHits.set(lastIndex, hit);
            } else {
                orderedHits.add(hit);
            }
        }

        ArrayList<Cluster> clusters = new ArrayList<>();
        int cid = 1;
        int index = 0;
        while (index < orderedHits.size()) {
            Hit first = orderedHits.get(index);
            int sector = first.getSector();
            int layer = first.getLayer();
            int previousStrip = first.getStrip().getStrip();
            ArrayList<Hit> hits = new ArrayList<>();
            hits.add(first);
            index++;

            // A difference of two corresponds to one missing/bad strip and is
            // included in the same cluster by the deployed dense scan.
            while (index < orderedHits.size()) {
                Hit hit = orderedHits.get(index);
                int strip = hit.getStrip().getStrip();
                if (hit.getSector() != sector || hit.getLayer() != layer
                        || strip > previousStrip + 2) {
                    break;
                }
                hits.add(hit);
                previousStrip = strip;
                index++;
            }

            Cluster cluster = new Cluster(first.getDetector(), first.getType(),
                    sector, layer, cid++);
            cluster.setId(clusters.size() + 1);
            cluster.addAll(hits);
            if (hits.size() > 2) {
                for (int hitIndex = 1; hitIndex < hits.size() - 1; hitIndex++) {
                    Hit hit = hits.get(hitIndex);
                    double energy = hit.getStrip().getEdep();
                    double previousEnergy = hits.get(hitIndex - 1).getStrip().getEdep();
                    double nextEnergy = hits.get(hitIndex + 1).getStrip().getEdep();
                    if (energy < previousEnergy && energy < nextEnergy) {
                        hit.getStrip().setEdep(0.5 * (previousEnergy + nextEnergy));
                    }
                }
            }
            for (Hit hit : hits) {
                hit.setAssociatedClusterID(cluster.getId());
            }
            cluster.calc_CentroidParams();
            Collections.sort(cluster);
            clusters.add(cluster);
        }
        return clusters;
    }

    private static boolean sameModuleStrip(Hit first, Hit second) {
        return first.getSector() == second.getSector()
                && first.getLayer() == second.getLayer()
                && first.getStrip().getStrip() == second.getStrip().getStrip();
    }

}
