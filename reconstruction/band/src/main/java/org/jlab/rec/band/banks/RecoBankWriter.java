package org.jlab.rec.band.banks;

import static org.jlab.rec.band.util.BandIdentifiers.barId;

import java.util.ArrayList;

import org.jlab.clas.detector.BandHitStatus;
import org.jlab.io.base.DataBank;
import org.jlab.io.base.DataEvent;
import org.jlab.rec.band.hit.BandHit;
import org.jlab.rec.band.hit.BandHitCandidate;
import org.jlab.rec.band.hit.BandNeutronSelector;
import org.jlab.rec.band.constants.CalibrationConstantsLoader;



public class RecoBankWriter {

    public static DataBank fillBandHitBanks(DataEvent event, ArrayList<BandHit> hitlist) {
        return fillBandHitBanks(event, hitlist, null);
    }

    private static DataBank fillBandHitBanks(DataEvent event, ArrayList<BandHit> hitlist,
            BandNeutronSelector.Result neutron) {
        if (hitlist == null || hitlist.isEmpty()) return null;

		// Every reconstructed hit carries the same event classification.
		boolean laser = hitlist.get(0).GetStatus() == 1;
		
		DataBank bank;
		if (laser) {
			bank =  event.createBank("BAND::laser", hitlist.size());
		}
		else {
			bank =  event.createBank("BAND::hits", hitlist.size());
		}
		
		if (bank == null) {
			System.err.println("COULD NOT CREATE A BAND::Hits/laser BANK in RecoBankWriter.fillBandHitBanks!!!!!!");
			return null;
		}

		//i just numbers the hits 
		for(int i = 0; i < hitlist.size(); i++) {
			bank.setShort("id",i, (short)(i+1));

			bank.setByte("sector",i, (byte) hitlist.get(i).GetSector());
			bank.setByte("layer",i, (byte) hitlist.get(i).GetLayer());
			bank.setShort("component",i, (short) hitlist.get(i).GetComponent());

			int barKey = barId(hitlist.get(i).GetSector(), hitlist.get(i).GetLayer(), hitlist.get(i).GetComponent());
            double combo_adc;
            if(hitlist.get(i).GetEnergy()!=null) {
                combo_adc=hitlist.get(i).GetEnergy();
            } else {
                        double energyconvert_params[] = CalibrationConstantsLoader.ENERGY_CONVERT.get( Integer.valueOf(barKey) );                        
                        double parA = energyconvert_params[0];
                        double parB = energyconvert_params[1];
                        double parC = energyconvert_params[2];                            
                      
                        combo_adc = Math.sqrt(hitlist.get(i).GetAdcLeft() * hitlist.get(i).GetAdcRight());
			combo_adc = parA + parB*combo_adc + parC*combo_adc*combo_adc;

            }

			//bank.setFloat("energy", i, (float) Math.sqrt(hitlist.get(i).GetAdcLeft() * hitlist.get(i).GetAdcRight()));
			bank.setFloat("energy", i, (float) combo_adc);
			bank.setFloat("time",i, (float) hitlist.get(i).GetMeanTime_TDC());
		
			bank.setFloat("x",i, (float) (hitlist.get(i).GetX()));
			bank.setFloat("y",i, (float) (hitlist.get(i).GetY()));
			bank.setFloat("z",i, (float) (hitlist.get(i).GetZ()));
			bank.setFloat("ex",i, (float) (hitlist.get(i).GetUx()));
			bank.setFloat("ey",i, (float) (hitlist.get(i).GetUy()));
			bank.setFloat("ez",i, (float) (hitlist.get(i).GetUz()));

			bank.setFloat("timeFadc",i, (float) hitlist.get(i).GetMeanTime_FADC());
			bank.setFloat("difftime",i, (float) hitlist.get(i).GetDiffTime_TDC());
			bank.setFloat("difftimeFadc",i, (float) hitlist.get(i).GetDiffTime_FADC());

			bank.setShort("indexLpmt",i, (short) hitlist.get(i).GetIndexLpmt());
			bank.setShort("indexRpmt",i, (short) hitlist.get(i).GetIndexRpmt()); 

            int status = hitlist.get(i).GetStatus();
            if (!laser && neutron != null) {
                // leadRow indexes this same unfiltered, unreordered hit list.
                int digit = i == neutron.leadRow() ? neutron.decision() : 0;
                status = BandHitStatus.encode(status, digit);
            }
            bank.setShort("status", i, (short) status);
		}
		return bank;

	}
	
	public static DataBank fillBandCandidateBank(DataEvent event, ArrayList<BandHitCandidate> candidatelist) {

		if (candidatelist == null) {
			return null;
		}
		DataBank bank =  event.createBank("BAND::rawhits", candidatelist.size());

		if (bank == null) {
			System.err.println("COULD NOT CREATE A BAND::rawhits BANK in RecoBankWriter.fillBandRawhitsBank!!!!!!");
			return null;
		}

		//i just numbers the hits
		for(int i =0;  i<candidatelist.size(); i++) {
			bank.setShort("id",i, (short)(i+1));

			bank.setByte("sector",i, (byte) candidatelist.get(i).GetSector());
			bank.setByte("layer",i, (byte) candidatelist.get(i).GetLayer());
			bank.setShort("component",i, (short) candidatelist.get(i).GetComponent());
			bank.setShort("side",i, (short) candidatelist.get(i).GetSide());
			bank.setFloat("adc",i, (float) candidatelist.get(i).GetAdc());	
			bank.setFloat("ampl", i, (float) candidatelist.get(i).GetAmpl());
		
			bank.setFloat("time",i, (float) candidatelist.get(i).GetTdc());
			bank.setFloat("timeFadc",i, (float) candidatelist.get(i).GetFtdc());
			bank.setFloat("timeCorr",i, (float) candidatelist.get(i).GetTimeCorr());
			
			bank.setShort("indexTdc",i, (short) candidatelist.get(i).GetIndexTdc());
			bank.setShort("indexAdc",i, (short) candidatelist.get(i).GetIndexAdc()); 			

		}
		return bank;

	}
	
	

	public static void appendBANDBanks(DataEvent event,ArrayList<BandHitCandidate> candidatelist, ArrayList<BandHit> hitlist) {
        appendBANDBanks(event, candidatelist, hitlist, null);
    }

    /** Serialize neutron selection as part of the hit row without changing hit ordering or links. */
    public static void appendBANDBanks(DataEvent event, ArrayList<BandHitCandidate> candidatelist,
            ArrayList<BandHit> hitlist, BandNeutronSelector.Result neutron) {

		//check if candidatelist is not empty (just to be sure, this is also checked in BANDEngine.
		if(candidatelist.size()>0){
			DataBank rawhits = fillBandCandidateBank((DataEvent) event, candidatelist);
			if (rawhits != null) {
				event.appendBank(rawhits);
			}
			else {
				System.err.println("COULD NOT APPEND BAND::rawhits to the event in RecoBankWriter.appendBANDBanks!");
			}
		}
		//check if hitlist is not empty
		if(hitlist.size()>0){
			DataBank hits = fillBandHitBanks(event, hitlist, neutron);
			if (hits != null) {
				event.appendBank(hits);
			}
			else {
				System.err.println("COULD NOT APPEND BAND::hits/laser to the event in RecoBankWriter.appendBANDBanks!");
			}
		}
	}

}


