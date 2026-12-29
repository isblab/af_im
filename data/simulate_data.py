"""
Contains classes to obtain simulated experimental data.
"""
from typing import List
import os, glob, copy, time, re, shutil
import numpy as np
import pandas as pd
from multiprocessing import Pool
import tqdm

from utils.utils import ( run_subprocess,
						read_json, write_json )


class SimulateCrosslinks():
	"""
	Simulate cross-linking data using JWalk.

	Inputs:
	----------
	jwalk_exec: JWalk executable.
	pdb_ids_list: list of PDB IDs.
	pdb_struct_dir: dir contaiing the structure file for all complexes.
	jwalk_dir: dir for saving the JWalk output.
	struct_format: format for the structure file (.pdb/,cif).
	short_linker: Ca-Ca distance for Xls with short linker.
	long_linker: Ca-Ca distance for Xls with longer linker.
	num_xls: min no. of XLs needed (both short and long).
	cores: no. of CPU cores to be used for parallelization.
	aa1, aa2: residues for which to obtain XLs from JWalk.
	identical_xl_residues: if True, XLs between identical residues are selected.
	"""
	def __init__( self,
		jwalk_exec: str,
		pdb_ids_list: List[str],
		pdb_struct_dir: str,
		jwalk_dir: str,
		struct_format: str,
		min_linker_length: float,
		max_linker_length: float,
		num_xls: int,
		cores: int,
		fp_xls_offset: int = 20,
		aa1: str = "LYS",
		aa2: str = "LYS",
		identical_xl_residues: bool = True,
		inter_xls: bool = True,
		reinit_logs: bool = False
		):
		self.jwalk_exec = jwalk_exec
		self.pdb_ids_list = pdb_ids_list
		self.pdb_struct_dir = pdb_struct_dir
		self.jwalk_dir = jwalk_dir
		self.struct_format = struct_format
		self.min_linker_length = min_linker_length
		self.max_linker_length = max_linker_length
		# self.long_linker = long_linker
		self.num_xls = num_xls
		self.cores = cores
		self.aa1 = aa1
		self.aa2 = aa2
		self.identical_xl_residues = identical_xl_residues
		# Distanace offset to consider a FP XL
		self.fp_xls_offset = fp_xls_offset
		# If True, select only inter-protein XLs else intra-protein XLs
		self.inter_xls = inter_xls
		# If true, reinitialize logs even when the file exists.
		self.reinit_logs = reinit_logs

		self.xl_file_paths = {}
		self.xls_dict = {}


	def forward( self ):
		"""
		Run JWalk to obtain all simulated XLs for each entry.
			Save on disk.
		Select all interprotein XLs.
			Select TP XLS for:
				Short linker
				Long linker
			Also select FP XLs
		Note: True positive (TP/tp); False positive (FP/fp); Cross-link (XL)
		"""
		t_start = time.perf_counter()
		self.initialize_logs_dict()
		self.create_xl_file_paths()

		self.jwalk_logs["Total_pdb_ids"] = len( self.pdb_ids_list )

		self.get_simulated_xls_jwalk()
		self.select_xls_for_benchmark()

		t_end = time.perf_counter()
		time_taken = t_end - t_start
		self.jwalk_logs["selected_entry_ids"] = len( self.xls_dict )
		self.jwalk_logs["time_taken"] = time_taken
		write_json( self.jwalk_logs, self.logs_file )


	def initialize_logs_dict( self ):
		"""
		Create an empty logs dict with all required keys.
		"""
		self.logs_file = os.path.join( self.jwalk_dir, "Logs_jwalk.json" )
		if os.path.exists( self.logs_file ) and not self.reinit_logs:
			self.jwalk_logs = read_json( self.logs_file )
		else:
			self.jwalk_logs = {
			k:[[], 0] for k in ["failed_to_run_jwalk", "no_xls",
				"entry_id_with_xls", "no_intra_xls", "no_inter_xls",
				"too_few_xls", "no_fp_xls", "selected_entry_ids"
				]
			}

	def create_xl_file_paths( self ):
		"""
		Jwalk writes a .txt file containing all the computed XLs.
		For each entry, create the path for the JWalk XLs .csv file.
		"""
		for entry_id in self.pdb_ids_list:
			xl_file = f"{entry_id}_jwalk.csv"
			self.xl_file_paths[entry_id] = os.path.join(
				self.jwalk_dir,
				xl_file )

	################################################################################
	def run_jwalk( self, entry_id: str, aa1: str, aa2: str ):
		"""
		Run Jwalk to obtain XLs given a .pdb file.
		Remove the structure file once JWalk run is complete.

		Inputs:
		----------
		entry_id: PDB identifier for a system.
		"""
		cmd = [
		f"{self.jwalk_exec}",
		"-i", f"./{entry_id}.pdb",
		"-aa1", f"{aa1}",
		"-aa2", f"{aa2}"
		# "-i", f"{struct_file}",
		]

		run_subprocess( cmd )


	def parse_jwalk_output( self, entry_id: str ) -> pd.DataFrame:
		"""
		Jwalk writes a .txt file containing all the XLs within
			the output dir named Jwalk_results.
		Parse the file and return as a pd.DataFrame.

		JWalk provides the following info:
			Index, Model (input file name)
			Atom1 --> AA-RES-CHAIN-CA
			Atom2 --> AA-RES-CHAIN-CA
				Atom field may have 1 or 2 hyphens (e.g. 8sjj).
			SASD --> Solvent accessible surface distance.
			Eculidean distance --> distance between CA atoms.

		Inputs:
		----------
		entry_id: PDB identifier for a system.
		"""
		xl_file_path = glob.glob( f"./Jwalk_results/{entry_id}_*.txt" )
		if len( xl_file_path ) == 0:
			xl_df = None
		else:
			xl_file_path = xl_file_path[0]
			xl_df = pd.read_csv( xl_file_path, sep = "\s+" ) # delim_whitespace = True
		os.remove( xl_file_path )
		return xl_df

	################################################################################
	def get_simulated_xls_jwalk( self ):
		"""
		Run JWalk to obtain XLs for each entry.
		Parse the JWalk output file and convert to a pd.DataFrame.
		Save on disk.
		"""
		for idx, entry_id in enumerate( self.pdb_ids_list ):
			print( f"{idx}/{len( self.pdb_ids_list )} --> {entry_id}" )
			xl_file = self.xl_file_paths[entry_id]
			if entry_id in self.jwalk_logs["entry_id_with_xls"][0] and os.path.exists( xl_file ):
				print( f"JWalk XLs already exist for {entry_id}..." )
				continue
			else:
				xl_df = self.get_xls_for_entry_id( entry_id )
				if xl_df is None:
					self.jwalk_logs["failed_to_run_jwalk"][0].append( entry_id )
					self.jwalk_logs["failed_to_run_jwalk"][1] += 1
				elif len( xl_df ) == 0:
					self.jwalk_logs["no_xls"][0].append( entry_id )
					self.jwalk_logs["no_xls"][1] += 1
				else:
					self.jwalk_logs["entry_id_with_xls"][0].append( entry_id )
					self.jwalk_logs["entry_id_with_xls"][1] += 1
					xl_df.to_csv( xl_file, index = False )
				# Log after processing each entry_id.
				write_json( self.jwalk_logs, self.logs_file )
		shutil.rmtree( "./Jwalk_results/" )


	def get_xls_for_entry_id( self, entry_id: str ) -> pd.DataFrame:
		"""
		Given an entry_ids, obtain inter-protein XLs.
			1. Copy PDB file to JWalk dir.
				JWalk needs the PDB file in the current dir to run.
				Instead of moving to the PDB dir, I am copying the
					PDB to the current dir and running JWalk.
			2. Run Jwalk.
			3. Parse the JWalk output and return a pd.DataFrame.

		Inputs:
		----------
		entry_id: PDB identifier for a system.
		"""
		struct_file = os.path.join( self.pdb_struct_dir,
									f"{entry_id}.{self.struct_format}" )

		# Copy PDB file to current dir.
		run_subprocess( ["cp", f"{struct_file}", "./"] )

		print( f"Running JWalk for {entry_id}..." )
		xl_df = pd.DataFrame()
		for aa1 in self.aa1:
			for aa2 in self.aa2:
				if self.identical_xl_residues:
					if aa1 != aa2:
						continue
				print( f"Obtaining XLs for {aa1}-{aa2}" )
				self.run_jwalk( entry_id = entry_id, aa1 = aa1, aa2 = aa2 )
				df = self.parse_jwalk_output( entry_id )

				if df.empty:
					continue

				if xl_df.empty:
					xl_df = df
				else:
					xl_df = pd.concat( [xl_df, df] )
		# Delete the structure file.
		os.remove( f"./{entry_id}.pdb" )
		return xl_df

	################################################################################
	################################################################################
	def select_xls_for_benchmark( self ):
		"""
		For each entry_id,
			Select all XLs as specified:
				Either interprotein or intraprotein.
			Select XLs with short linker.
			Select XLs with long linker.
			Also select false positive (FP) XLs.
		An entry_id is selected only if it has short, long and FP XLs.
		"""
		for entry_id in self.jwalk_logs["entry_id_with_xls"][0]:
			xl_file = self.xl_file_paths[entry_id]
			df = pd.read_csv( xl_file )
			if self.inter_xls:
				xls = df[
					df["Atom1"].str.split( r'-{1,2}' ).str[2] !=
					df["Atom2"].str.split( r'-{1,2}' ).str[2]
					]
			else:
				xls = df[
					df["Atom1"].str.split( r'-{1,2}' ).str[2] ==
					df["Atom2"].str.split( r'-{1,2}' ).str[2]
					]

			# Skip an entry if no inter/intra-protein XLs exist.
			key = "no_inter_xls" if self.inter_xls else "no_intra_xls"
			if len( xls ) == 0 and entry_id not in self.jwalk_logs[key][0]:
				self.jwalk_logs[key][0].append( entry_id )
				self.jwalk_logs[key][1] += 1
				continue

			crosslinks = self.select_tp_xls( xls = xls )
			# Skip an entry if no short XLs exist.
			if len( crosslinks ) < self.num_xls:
				self.jwalk_logs["too_few_xls"][0].append( entry_id )
				self.jwalk_logs["too_few_xls"][1] += 1
				continue

			fp_xl_df = self.select_fp_xls( xls = xls )
			# Skip an entry if no FP XLs exist.
			if len( fp_xl_df ) == 0 and entry_id not in self.jwalk_logs["no_fp_xls"][0]:
				self.jwalk_logs["no_fp_xls"][0].append( entry_id )
				self.jwalk_logs["no_fp_xls"][1] += 1
				continue

			self.xls_dict[entry_id] = {
				"tp_xls": crosslinks,
				"fp_xls": fp_xl_df
			}


	def select_tp_xls( self,
		xls: pd.DataFrame
	) -> pd.DataFrame:
		"""
		Select XLs with SASD min-max linker length.
		XL file format: prot1,res1,prot2,res2

		Inputs:
		----------
		xls: dataframe containing JWalk predicted XLs.

		Returns:
		----------
		crosslinks: dataframe containing crosslinks with SASD within min-max bounds.
		"""
		crosslinks = pd.DataFrame()
		selected_xls = xls.loc[xls["SASD"] <= self.max_linker_length]
		selected_xls = selected_xls.loc[xls["SASD"] > self.min_linker_length]
		for i in [1, 2]:
			crosslinks[f"prot{i}"] = selected_xls[f"Atom{i}"].str.split( r'-{1,2}' ).str[2]
			crosslinks[f"res{i}"] = selected_xls[f"Atom{i}"].str.split( r'-{1,2}' ).str[1]
		crosslinks = crosslinks.reset_index( drop = True )
		return crosslinks


	def select_fp_xls(
		self,
		xls: pd.DataFrame
	) -> pd.DataFrame:
		"""
		Select FP XLs with SASD >self.max_linker_length length+20 angstorm.
			We consider that XLs greater than the max linker lengtn+20 angstorm
				as false positives.
			These XLs can physically form but are implausible at the max
				linger length (adversarial XLs).
			Sort the FP XLs in descending order.
		XL file format: prot1,res1,prot2,res2

		Inputs:
		----------
		xls: dataframe containing JWalk predicted XLs.

		Returns:
		----------
		fp_xl_df: dataframe containing FP XLs.
		"""
		fp_xl_df = pd.DataFrame()
		fp_xls = xls.loc[xls["SASD"] > self.max_linker_length+self.fp_xls_offset]
		fp_xls = fp_xls.sort_values( by = "SASD", ascending = False )
		for i in [1, 2]:
			fp_xl_df[f"prot{i}"] = fp_xls[f"Atom{i}"].str.split( r'-{1,2}' ).str[2]
			fp_xl_df[f"res{i}"] = fp_xls[f"Atom{i}"].str.split( r'-{1,2}' ).str[1]

		fp_xl_df = fp_xl_df.reset_index( drop = True )
		return fp_xl_df

